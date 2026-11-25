use graph_connectivity::{DynamicGraph, EdgeId, Monoid, Vertex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
struct WrappingSum(u64);

impl Monoid for WrappingSum {
    fn identity() -> Self {
        Self(0)
    }

    fn combine(&self, other: &Self) -> Self {
        Self(self.0.wrapping_add(other.0))
    }
}

#[derive(Clone, Copy)]
struct ReferenceEdge {
    u: u32,
    v: u32,
    active: bool,
}

struct ReferenceGraph {
    values: Vec<Option<u64>>,
    edges: Vec<ReferenceEdge>,
}

impl ReferenceGraph {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            edges: Vec::new(),
        }
    }

    fn insert_vertex(&mut self, vertex: Vertex, value: u64) {
        let index = vertex.get() as usize;
        if index == self.values.len() {
            self.values.push(Some(value));
        } else {
            self.values[index] = Some(value);
        }
    }

    fn remove_vertex(&mut self, vertex: Vertex) {
        self.values[vertex.get() as usize] = None;
        for edge in &mut self.edges {
            if edge.active && (edge.u == vertex.get() || edge.v == vertex.get()) {
                edge.active = false;
            }
        }
    }

    fn insert_edge(&mut self, u: Vertex, v: Vertex) -> usize {
        let index = self.edges.len();
        self.edges.push(ReferenceEdge {
            u: u.get(),
            v: v.get(),
            active: true,
        });
        index
    }

    fn remove_edge(&mut self, index: usize) {
        self.edges[index].active = false;
    }

    fn reachable(&self, source: u32, excluded_edge: Option<usize>) -> Vec<bool> {
        let mut seen = vec![false; self.values.len()];
        let mut stack = vec![source as usize];
        seen[source as usize] = true;

        while let Some(current) = stack.pop() {
            for (index, edge) in self.edges.iter().enumerate() {
                if !edge.active || Some(index) == excluded_edge {
                    continue;
                }

                let neighbor = if edge.u as usize == current {
                    Some(edge.v as usize)
                } else if edge.v as usize == current {
                    Some(edge.u as usize)
                } else {
                    None
                };
                if let Some(neighbor) = neighbor.filter(|&neighbor| !seen[neighbor]) {
                    seen[neighbor] = true;
                    stack.push(neighbor);
                }
            }
        }

        seen
    }

    fn component(&self, vertex: Vertex) -> Vec<u32> {
        self.reachable(vertex.get(), None)
            .into_iter()
            .enumerate()
            .filter_map(|(index, reached)| reached.then_some(index as u32))
            .collect()
    }

    fn fold(&self, vertex: Vertex) -> u64 {
        self.reachable(vertex.get(), None)
            .into_iter()
            .enumerate()
            .filter_map(
                |(index, reached)| {
                    if reached { self.values[index] } else { None }
                },
            )
            .fold(0, u64::wrapping_add)
    }

    fn is_bridge(&self, edge_index: usize) -> bool {
        let edge = self.edges[edge_index];
        !self.reachable(edge.u, Some(edge_index))[edge.v as usize]
    }
}

#[derive(Clone, Copy)]
struct TestEdge {
    graph_id: EdgeId,
    reference_index: usize,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn index(&mut self, len: usize) -> usize {
        self.next() as usize % len
    }
}

#[test]
fn randomized_operations_match_reference_multigraph() {
    const STEPS: usize = 6_000;
    const MAX_VERTICES: usize = 32;
    const MAX_EDGES: usize = 128;

    let mut graph = DynamicGraph::<WrappingSum>::new();
    let mut reference = ReferenceGraph::new();
    let mut live_vertices = Vec::new();
    let mut live_edges = Vec::<TestEdge>::new();
    let mut rng = Rng(0x6a09_e667_f3bc_c909);
    let mut operation_counts = [0usize; 8];

    for value in 0..12u64 {
        let vertex = graph.insert_vertex(WrappingSum(value.wrapping_mul(17)));
        reference.insert_vertex(vertex, value.wrapping_mul(17));
        live_vertices.push(vertex);
    }

    // Seed a self-loop and a parallel pair so both cases are covered independent of the PRNG.
    let loop_id = graph.insert_edge(live_vertices[0], live_vertices[0]);
    let loop_index = reference.insert_edge(live_vertices[0], live_vertices[0]);
    live_edges.push(TestEdge {
        graph_id: loop_id,
        reference_index: loop_index,
    });
    for _ in 0..2 {
        let id = graph.insert_edge(live_vertices[1], live_vertices[2]);
        let reference_index = reference.insert_edge(live_vertices[1], live_vertices[2]);
        live_edges.push(TestEdge {
            graph_id: id,
            reference_index,
        });
    }
    assert!(!graph.is_bridge(loop_id));
    assert!(graph.is_connected(live_vertices[1], live_vertices[2]));
    assert!(
        live_edges
            .iter()
            .take(3)
            .all(|edge| !graph.is_bridge(edge.graph_id))
    );

    for step in 0..STEPS {
        let operation = (rng.next() % 8) as usize;
        let mut operation = operation;

        if live_vertices.len() >= MAX_VERTICES && operation == 0 {
            operation = 1;
        }

        match operation {
            0 => {
                let value = rng.next();
                let vertex = graph.insert_vertex(WrappingSum(value));
                reference.insert_vertex(vertex, value);
                live_vertices.push(vertex);
            }
            1 if live_vertices.len() > 4 => {
                let vertex_index = rng.index(live_vertices.len());
                let vertex = live_vertices.swap_remove(vertex_index);
                graph.remove_vertex(vertex);
                reference.remove_vertex(vertex);
                live_edges.retain(|edge| reference.edges[edge.reference_index].active);
            }
            1 => {
                let u = live_vertices[rng.index(live_vertices.len())];
                let v = live_vertices[rng.index(live_vertices.len())];
                let id = graph.insert_edge(u, v);
                let reference_index = reference.insert_edge(u, v);
                live_edges.push(TestEdge {
                    graph_id: id,
                    reference_index,
                });
            }
            2 if live_edges.len() < MAX_EDGES => {
                let (u, v) = if !live_edges.is_empty() && rng.next() % 3 == 0 {
                    let edge =
                        reference.edges[live_edges[rng.index(live_edges.len())].reference_index];
                    (Vertex::new(edge.u).unwrap(), Vertex::new(edge.v).unwrap())
                } else {
                    (
                        live_vertices[rng.index(live_vertices.len())],
                        live_vertices[rng.index(live_vertices.len())],
                    )
                };
                let id = graph.insert_edge(u, v);
                let reference_index = reference.insert_edge(u, v);
                live_edges.push(TestEdge {
                    graph_id: id,
                    reference_index,
                });
            }
            2 => {
                let edge_index = rng.index(live_edges.len());
                let edge = live_edges.swap_remove(edge_index);
                graph.remove_edge(edge.graph_id);
                reference.remove_edge(edge.reference_index);
            }
            3 if !live_edges.is_empty() => {
                let edge_index = rng.index(live_edges.len());
                let edge = live_edges.swap_remove(edge_index);
                graph.remove_edge(edge.graph_id);
                reference.remove_edge(edge.reference_index);
            }
            3 => {
                let u = live_vertices[rng.index(live_vertices.len())];
                let v = live_vertices[rng.index(live_vertices.len())];
                let id = graph.insert_edge(u, v);
                let reference_index = reference.insert_edge(u, v);
                live_edges.push(TestEdge {
                    graph_id: id,
                    reference_index,
                });
            }
            4 => {
                let u = live_vertices[rng.index(live_vertices.len())];
                let v = live_vertices[rng.index(live_vertices.len())];
                let expected = reference.reachable(u.get(), None)[v.get() as usize];
                assert_eq!(
                    graph.is_connected(u, v),
                    expected,
                    "connectivity at step {step}"
                );
            }
            5 if !live_edges.is_empty() => {
                let edge = live_edges[rng.index(live_edges.len())];
                let expected = reference.is_bridge(edge.reference_index);
                assert_eq!(
                    graph.is_bridge(edge.graph_id),
                    expected,
                    "bridge at step {step}, edge {:?}",
                    edge.graph_id
                );
            }
            5 => {
                let vertex = live_vertices[rng.index(live_vertices.len())];
                assert_eq!(
                    graph.fold(vertex).0,
                    reference.fold(vertex),
                    "fold at step {step}"
                );
            }
            6 => {
                let vertex = live_vertices[rng.index(live_vertices.len())];
                let mut expected = reference.component(vertex);
                let mut actual = graph
                    .component_of(vertex)
                    .into_iter()
                    .map(Vertex::get)
                    .collect::<Vec<_>>();
                expected.sort_unstable();
                actual.sort_unstable();
                assert_eq!(actual, expected, "component at step {step}");
            }
            _ => {
                let vertex = live_vertices[rng.index(live_vertices.len())];
                assert_eq!(
                    graph.fold(vertex).0,
                    reference.fold(vertex),
                    "fold at step {step}"
                );
            }
        }

        operation_counts[operation] += 1;

        // Check a separate random query after every operation as well as the chosen operation.
        let u = live_vertices[rng.index(live_vertices.len())];
        let v = live_vertices[rng.index(live_vertices.len())];
        let expected = reference.reachable(u.get(), None)[v.get() as usize];
        assert_eq!(
            graph.is_connected(u, v),
            expected,
            "post-operation step {step}"
        );
    }

    assert!(operation_counts.iter().all(|&count| count > 0));
}

#[test]
fn million_vertex_scale_and_deletion_latency() {
    const VERTEX_COUNT: usize = 1_000_000;
    const LARGE_COMPONENT_SIZE: usize = 100_000;
    const TIMED_DELETIONS: usize = 128;

    let mut graph = DynamicGraph::<WrappingSum>::new();
    let vertices = (0..VERTEX_COUNT)
        .map(|index| graph.insert_vertex(WrappingSum(index as u64 + 1)))
        .collect::<Vec<_>>();

    // Keep the remaining vertices as singleton small components; make one large cyclic component.
    let mut path_edges = Vec::with_capacity(LARGE_COMPONENT_SIZE);
    for index in 0..LARGE_COMPONENT_SIZE - 1 {
        path_edges.push(graph.insert_edge(vertices[index], vertices[index + 1]));
    }
    let closing_edge = graph.insert_edge(vertices[0], vertices[LARGE_COMPONENT_SIZE - 1]);

    let expected_sum = (LARGE_COMPONENT_SIZE as u64) * (LARGE_COMPONENT_SIZE as u64 + 1) / 2;
    assert_eq!(graph.fold(vertices[0]).0, expected_sum);
    assert!(graph.is_connected(vertices[0], vertices[LARGE_COMPONENT_SIZE - 1]));
    assert!(!graph.is_bridge(path_edges[0]));

    let frame_budget = if cfg!(debug_assertions) {
        Duration::from_millis(500)
    } else {
        Duration::from_millis(16)
    };
    let mut maximum = Duration::ZERO;

    for deletion in 0..TIMED_DELETIONS {
        let path_index = deletion * (LARGE_COMPONENT_SIZE - 1) / TIMED_DELETIONS;
        let edge = path_edges[path_index];
        let u = vertices[path_index];
        let v = vertices[path_index + 1];
        let start = Instant::now();

        assert!(graph.is_connected(u, v));
        let _component_fold = graph.fold(u);
        assert_eq!(graph.is_bridge(edge), deletion != 0);
        graph.remove_edge(edge);

        maximum = maximum.max(start.elapsed());
        assert_eq!(
            graph.is_connected(u, v),
            deletion == 0,
            "connectivity after deletion {deletion}"
        );
    }

    // The closing edge is still valid after all sampled path-edge deletions.
    let _ = graph.is_connected(vertices[0], vertices[LARGE_COMPONENT_SIZE - 1]);
    let _ = graph.fold(vertices[0]);
    assert!(
        maximum < frame_budget,
        "maximum deletion/query latency was {maximum:?}"
    );
    println!(
        "1,000,000 vertices; large component size {LARGE_COMPONENT_SIZE}; max timed deletion {maximum:?} (budget {frame_budget:?})"
    );

    // Keep the closing edge alive until the end of the measured workload.
    graph.remove_edge(closing_edge);
}
