use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use graph_connectivity::{DynamicGraph, EdgeId, Vertex};
use petgraph::algo::{bridges, has_path_connecting};
use petgraph::graph::{NodeIndex, UnGraph};
use petgraph::visit::{Dfs, EdgeRef};

const UPDATE_PASSES: usize = 5;

struct CountingAllocator;

#[derive(Clone, Copy)]
struct Tracker {
    target: Option<&'static str>,
    net: i128,
    live: i128,
    peak: usize,
}

thread_local! {
    static TRACKER: Cell<Tracker> = const { Cell::new(Tracker {
        target: None,
        net: 0,
        live: 0,
        peak: 0,
    }) };
}

#[derive(Clone, Copy)]
struct MemoryRecord {
    target: &'static str,
    net_bytes: i128,
    peak_bytes: usize,
}

static MEMORY_RECORDS: OnceLock<Mutex<Vec<MemoryRecord>>> = OnceLock::new();

fn record_allocation(delta: i128) {
    let _ = TRACKER.try_with(|tracker| {
        let mut state = tracker.get();
        if state.target.is_some() {
            state.net += delta;
            state.live += delta;
            state.peak = state.peak.max(state.live.max(0) as usize);
            tracker.set(state);
        }
    });
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            record_allocation(layout.size() as i128);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        record_allocation(-(layout.size() as i128));
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_pointer = unsafe { System.realloc(pointer, layout, new_size) };
        if !new_pointer.is_null() {
            record_allocation(new_size as i128 - layout.size() as i128);
        }
        new_pointer
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

/// Limits accounting to one explicit scope; unrelated benchmark work is ignored.
struct Measure {
    target: &'static str,
}

impl Measure {
    fn new(target: &'static str) -> Self {
        TRACKER.with(|tracker| {
            let current = tracker.get();
            assert!(current.target.is_none(), "nested memory measurements");
            tracker.set(Tracker {
                target: Some(target),
                net: 0,
                live: 0,
                peak: 0,
            });
        });
        Self { target }
    }
}

impl Drop for Measure {
    fn drop(&mut self) {
        let record = TRACKER.with(|tracker| {
            let mut state = tracker.get();
            assert_eq!(state.target, Some(self.target));
            state.target = None;
            tracker.set(state);
            MemoryRecord {
                target: self.target,
                net_bytes: state.net,
                peak_bytes: state.peak,
            }
        });

        MEMORY_RECORDS
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(record);
    }
}

fn measured<T>(target: &'static str, operation: impl FnOnce() -> T) -> (T, MemoryRecord) {
    let record_index = MEMORY_RECORDS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let measure = Measure::new(target);
    let result = operation();
    drop(measure);
    let records = MEMORY_RECORDS
        .get()
        .expect("measurement record initialized")
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let record = records[record_index];
    assert_eq!(record.target, target);
    (result, record)
}

struct XorShift32(u32);

impl XorShift32 {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

#[derive(Clone, Copy)]
enum Update {
    Insert { slot: usize, u: usize, v: usize },
    Remove { slot: usize },
}

struct Scenario {
    name: &'static str,
    n: usize,
    m: usize,
    initial_edges: Vec<(usize, usize)>,
    queries: Vec<(usize, usize)>,
    sources: Vec<usize>,
    updates: Vec<Update>,
    slot_count: usize,
    bridge_query_count: usize,
}

impl Scenario {
    fn new(
        name: &'static str,
        n: usize,
        m: usize,
        q: usize,
        k: usize,
        u: usize,
        bridge_query_count: usize,
    ) -> Self {
        assert!(u.is_multiple_of(2));
        let mut random = XorShift32(0x1234_5678);
        let mut initial_edges = Vec::with_capacity(m);
        for _ in 0..m {
            let state = random.next();
            initial_edges.push(((state >> 3) as usize % n, (state >> 11) as usize % n));
        }

        let mut queries = Vec::with_capacity(q);
        for _ in 0..q {
            let state = random.next();
            queries.push(((state >> 3) as usize % n, (state >> 11) as usize % n));
        }

        let mut sources = Vec::with_capacity(k);
        for _ in 0..k {
            sources.push(random.next() as usize % n);
        }

        let mut active_slots = (0..m).collect::<Vec<_>>();
        let mut next_slot = m;
        let mut updates = Vec::with_capacity(u);
        for operation in 0..u {
            if operation.is_multiple_of(2) {
                let state = random.next();
                let u = (state >> 3) as usize % n;
                let v = (state >> 11) as usize % n;
                updates.push(Update::Insert {
                    slot: next_slot,
                    u,
                    v,
                });
                active_slots.push(next_slot);
                next_slot += 1;
            } else {
                let index = random.next() as usize % active_slots.len();
                let slot = active_slots.swap_remove(index);
                updates.push(Update::Remove { slot });
            }
        }

        Self {
            name,
            n,
            m,
            initial_edges,
            queries,
            sources,
            updates,
            slot_count: next_slot,
            bridge_query_count,
        }
    }
}

fn build_ours(scenario: &Scenario) -> (DynamicGraph<()>, Vec<Vertex>, Vec<EdgeId>) {
    DynamicGraph::<()>::from_graph(vec![(); scenario.n], scenario.initial_edges.clone())
}

fn build_petgraph(
    scenario: &Scenario,
    vertices: &mut Vec<NodeIndex>,
    endpoints: &mut [(NodeIndex, NodeIndex)],
) -> UnGraph<(), ()> {
    let mut graph = UnGraph::<(), ()>::with_capacity(scenario.n, scenario.m);
    for _ in 0..scenario.n {
        vertices.push(graph.add_node(()));
    }
    for (slot, &(u, v)) in scenario.initial_edges.iter().enumerate() {
        let a = vertices[u];
        let b = vertices[v];
        graph.add_edge(a, b, ());
        endpoints[slot] = (a, b);
    }
    graph
}

fn elapsed_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn run_scenario(scenario: Scenario) {
    let mut our_slots = vec![None; scenario.slot_count];
    // from_graph returns both handle vectors inside the measured scope; retain them for its memory result.
    let ((mut ours, our_build, mut our_vertices, initial_edge_ids), our_memory) =
        measured("ours-build", || {
            let start = Instant::now();
            let (graph, vertices, edge_ids) = build_ours(&scenario);
            (graph, start.elapsed(), vertices, edge_ids)
        });
    for (slot, edge_id) in initial_edge_ids.iter().copied().enumerate() {
        our_slots[slot] = Some(edge_id);
    }

    let mut pet_vertices = Vec::with_capacity(scenario.n);
    let mut pet_endpoints = vec![(NodeIndex::new(0), NodeIndex::new(0)); scenario.slot_count];
    let ((mut petgraph, pet_build), pet_memory) = measured("petgraph-build", || {
        let start = Instant::now();
        let graph = build_petgraph(&scenario, &mut pet_vertices, &mut pet_endpoints);
        (graph, start.elapsed())
    });

    // Preserve the post-build state before either update table or graph is mutated.
    let our_slots_initial = our_slots.clone();
    let pet_endpoints_initial = pet_endpoints.clone();
    let petgraph_initial = petgraph.clone();

    for &(u, v) in scenario.queries.iter().take(32) {
        let expected = has_path_connecting(&petgraph, pet_vertices[u], pet_vertices[v], None);
        assert_eq!(
            ours.is_connected(our_vertices[u], our_vertices[v]),
            expected
        );
    }

    let start = Instant::now();
    let mut our_checksum = 0usize;
    for &(u, v) in &scenario.queries {
        our_checksum ^= usize::from(black_box(
            ours.is_connected(our_vertices[u], our_vertices[v]),
        ));
    }
    black_box(our_checksum);
    let our_query = start.elapsed();

    let start = Instant::now();
    let mut pet_checksum = 0usize;
    for &(u, v) in &scenario.queries {
        pet_checksum ^= usize::from(black_box(has_path_connecting(
            &petgraph,
            pet_vertices[u],
            pet_vertices[v],
            None,
        )));
    }
    black_box(pet_checksum);
    let pet_query = start.elapsed();

    let start = Instant::now();
    let mut our_component_size = 0usize;
    for &source in &scenario.sources {
        our_component_size += ours.component_of(our_vertices[source]).len();
    }
    black_box(our_component_size);
    let our_components = start.elapsed();

    let start = Instant::now();
    let mut pet_component_size = 0usize;
    for &source in &scenario.sources {
        let mut dfs = Dfs::new(&petgraph, pet_vertices[source]);
        while let Some(node) = dfs.next(&petgraph) {
            pet_component_size += 1;
            black_box(node);
        }
    }
    black_box(pet_component_size);
    let pet_components = start.elapsed();

    let insert_count = scenario
        .updates
        .iter()
        .filter(|update| matches!(update, Update::Insert { .. }))
        .count();
    let mut our_updates = Duration::MAX;
    let mut pet_updates = Duration::MAX;

    // Min over passes avoids one-time allocation and first-touch costs, reporting steady-state
    // per-op time. Rebuilds, clones, table restores, and petgraph capacity reservation are untimed.
    for _ in 0..UPDATE_PASSES {
        our_slots = our_slots_initial.clone();
        pet_endpoints = pet_endpoints_initial.clone();

        let (mut pass_ours, pass_our_vertices, pass_edge_ids) = build_ours(&scenario);
        for (slot, edge_id) in pass_edge_ids.into_iter().enumerate() {
            our_slots[slot] = Some(edge_id);
        }

        let mut pass_petgraph = petgraph_initial.clone();
        // A cloned Graph's Vec capacity matches its length; reserve inserts outside the timer.
        pass_petgraph.reserve_edges(insert_count);

        let start = Instant::now();
        for update in &scenario.updates {
            match *update {
                Update::Insert { slot, u, v } => {
                    our_slots[slot] =
                        Some(pass_ours.insert_edge(pass_our_vertices[u], pass_our_vertices[v]));
                }
                Update::Remove { slot } => {
                    pass_ours.remove_edge(our_slots[slot].take().expect("live edge slot"));
                }
            }
        }
        our_updates = our_updates.min(start.elapsed());

        let start = Instant::now();
        for update in &scenario.updates {
            match *update {
                Update::Insert { slot, u, v } => {
                    let a = pet_vertices[u];
                    let b = pet_vertices[v];
                    pass_petgraph.add_edge(a, b, ());
                    pet_endpoints[slot] = (a, b);
                }
                Update::Remove { slot } => {
                    let (a, b) = pet_endpoints[slot];
                    // Graph may move its last edge into the removed index; endpoint lookup avoids stale indices.
                    let edge = pass_petgraph.find_edge(a, b).expect("matching live edge");
                    pass_petgraph.remove_edge(edge).expect("edge found above");
                }
            }
        }
        pet_updates = pet_updates.min(start.elapsed());

        // Leave the last pass's post-update graphs and tables for the bridge phase.
        ours = pass_ours;
        our_vertices = pass_our_vertices;
        petgraph = pass_petgraph;
    }
    debug_assert_eq!(our_vertices.len(), scenario.n);

    // Both implementations query the same random subset of the live edges after all updates.
    let live_slots = our_slots
        .iter()
        .enumerate()
        .filter_map(|(slot, edge)| edge.is_some().then_some(slot))
        .collect::<Vec<_>>();
    let our_live_edges = live_slots
        .iter()
        .map(|&slot| our_slots[slot].expect("live edge slot"))
        .collect::<Vec<_>>();
    assert!(!live_slots.is_empty(), "bridge queries need a live edge");
    let mut bridge_random = XorShift32(0x9abc_def0);
    let bridge_query_indices = (0..scenario.bridge_query_count)
        .map(|_| bridge_random.next() as usize % live_slots.len())
        .collect::<Vec<_>>();

    // petgraph's bridge routine is defined for simple graphs. Mark parallel-edge queries so its
    // endpoint-pair result can be interpreted correctly for this multigraph workload.
    let bridge_query_is_single_edge = bridge_query_indices
        .iter()
        .map(|&query_index| {
            let slot = live_slots[query_index];
            let (a, b) = pet_endpoints[slot];
            petgraph.edges_connecting(a, b).count() == 1
        })
        .collect::<Vec<_>>();

    for (query_index, &is_single_edge) in bridge_query_is_single_edge.iter().take(8).enumerate() {
        // For parallel edges, endpoint-pair membership is ambiguous; skip that sanity assertion.
        if !is_single_edge {
            continue;
        }
        let live_index = bridge_query_indices[query_index];
        let slot = live_slots[live_index];
        let (a, b) = pet_endpoints[slot];
        let petgraph_bridges = bridges(&petgraph)
            .map(|edge| (edge.source(), edge.target()))
            .collect::<Vec<_>>();
        let expected = petgraph_bridges
            .iter()
            .any(|&(u, v)| (u == a && v == b) || (u == b && v == a));
        assert_eq!(ours.is_bridge(our_live_edges[live_index]), expected);
    }

    let start = Instant::now();
    let mut our_bridge_checksum = 0usize;
    for &query_index in &bridge_query_indices {
        our_bridge_checksum ^= usize::from(black_box(ours.is_bridge(our_live_edges[query_index])));
    }
    black_box(our_bridge_checksum);
    let our_bridges = start.elapsed();

    // `bridges` performs a full Tarjan DFS (O(V + E)) per query; this intentionally measures
    // naive per-edge use against our per-edge bridge query, not a one-time all-bridges pass.
    let start = Instant::now();
    let mut pet_bridge_checksum = 0usize;
    for (query_index, &live_index) in bridge_query_indices.iter().enumerate() {
        let slot = live_slots[live_index];
        let (a, b) = pet_endpoints[slot];
        let petgraph_bridges = bridges(&petgraph)
            .map(|edge| (edge.source(), edge.target()))
            .collect::<Vec<_>>();
        let is_bridge = bridge_query_is_single_edge[query_index]
            && petgraph_bridges
                .iter()
                .any(|&(u, v)| (u == a && v == b) || (u == b && v == a));
        pet_bridge_checksum ^= usize::from(black_box(is_bridge));
    }
    black_box(pet_bridge_checksum);
    let pet_bridges = start.elapsed();

    println!(
        "\nScenario {} (N={}, M={}, Q={}, K={}, U={}, Q_bridge={})",
        scenario.name,
        scenario.n,
        scenario.m,
        scenario.queries.len(),
        scenario.sources.len(),
        scenario.updates.len(),
        scenario.bridge_query_count
    );
    println!(
        "{:<12} {:>12} {:>14} {:>16} {:>18} {:>16} {:>18}",
        "metric", "ours", "petgraph", "ours_bytes", "petgraph_bytes", "ours_peak", "petgraph_peak"
    );
    println!(
        "time units: build is ms total; query/components/bridges are us per operation (single pass); updates are us per operation (min over {UPDATE_PASSES} passes)"
    );
    print_row(
        "build",
        our_build,
        pet_build,
        None,
        Some(MemoryColumns {
            ours_bytes: our_memory.net_bytes,
            petgraph_bytes: pet_memory.net_bytes,
            ours_peak: our_memory.peak_bytes,
            petgraph_peak: pet_memory.peak_bytes,
        }),
    );
    print_row(
        "query",
        our_query,
        pet_query,
        Some(scenario.queries.len()),
        None,
    );
    print_row(
        "components",
        our_components,
        pet_components,
        Some(scenario.sources.len()),
        None,
    );
    print_row(
        "updates",
        our_updates,
        pet_updates,
        Some(scenario.updates.len()),
        None,
    );
    print_row(
        "bridges",
        our_bridges,
        pet_bridges,
        Some(scenario.bridge_query_count),
        None,
    );
    println!(
        "bridge method: DynamicGraph per-edge query; petgraph full O(V + E) recomputation per query"
    );

    let edge_divisor = scenario.m.max(1) as f64;
    println!(
        "space: {:.1} ours bytes/initial edge; {:.1} petgraph bytes/initial edge (net live bytes)",
        our_memory.net_bytes as f64 / edge_divisor,
        pet_memory.net_bytes as f64 / edge_divisor
    );
    println!(
        "relative time (petgraph / ours; >1 means petgraph took longer): build {:.3}x, query {:.3}x, components {:.3}x, updates {:.3}x, bridges {:.3}x",
        ratio(pet_build, our_build),
        ratio(pet_query, our_query),
        ratio(pet_components, our_components),
        ratio(pet_updates, our_updates),
        ratio(pet_bridges, our_bridges)
    );
}

struct MemoryColumns {
    ours_bytes: i128,
    petgraph_bytes: i128,
    ours_peak: usize,
    petgraph_peak: usize,
}

fn print_row(
    metric: &str,
    ours: Duration,
    petgraph: Duration,
    operation_count: Option<usize>,
    memory: Option<MemoryColumns>,
) {
    fn show<T: std::fmt::Display>(value: Option<T>) -> String {
        value.map_or_else(|| "-".to_owned(), |value| value.to_string())
    }

    println!(
        "{:<12} {:>12.3} {:>14.3} {:>16} {:>18} {:>16} {:>18}",
        metric,
        display_time(ours, operation_count),
        display_time(petgraph, operation_count),
        show(memory.as_ref().map(|columns| columns.ours_bytes)),
        show(memory.as_ref().map(|columns| columns.petgraph_bytes)),
        show(memory.as_ref().map(|columns| columns.ours_peak)),
        show(memory.as_ref().map(|columns| columns.petgraph_peak))
    );
}

fn display_time(duration: Duration, operation_count: Option<usize>) -> f64 {
    match operation_count {
        None => elapsed_ms(duration),
        Some(count) => duration.as_secs_f64() * 1_000_000.0 / count.max(1) as f64,
    }
}

fn ratio(numerator: Duration, denominator: Duration) -> f64 {
    numerator.as_secs_f64() / denominator.as_secs_f64().max(f64::MIN_POSITIVE)
}

fn main() {
    for scenario in [
        Scenario::new("small", 100, 400, 1_000, 50, 1_000, 100),
        Scenario::new("large", 1_000, 4_000, 1_000, 50, 1_000, 100),
        Scenario::new("xl", 10_000, 40_000, 1_000, 50, 1_000, 100),
        Scenario::new("xxl", 100_000, 400_000, 1_000, 50, 1_000, 100),
    ] {
        run_scenario(scenario);
    }
}
