use std::alloc::{Allocator, Global};

use foundation::collections::slotvec::SlotVec;

use crate::{EdgeId, EulerTourTree, Monoid, NodeId, Vertex};

const MAX_LEVELS: usize = 24;

enum Forest<M: Monoid, A: Allocator> {
    Values(EulerTourTree<M, A>),
    Unit(EulerTourTree<(), A>),
}

impl<M: Monoid, A: Allocator> Forest<M, A> {
    fn new_vertex(&mut self, vertex: Vertex, value: M) -> NodeId {
        match self {
            Self::Values(tree) => tree.alloc_vertex(vertex, value),
            Self::Unit(tree) => tree.alloc_vertex(vertex, ()),
        }
    }

    fn free_vertex(&mut self, node: NodeId) {
        match self {
            Self::Values(tree) => tree.free_vertex(node),
            Self::Unit(tree) => tree.free_vertex(node),
        }
    }

    fn link(&mut self, u: NodeId, v: NodeId) -> (NodeId, NodeId) {
        match self {
            Self::Values(tree) => tree.link(u, v),
            Self::Unit(tree) => tree.link(u, v),
        }
    }

    fn cut(&mut self, uv: NodeId, vu: NodeId) {
        match self {
            Self::Values(tree) => tree.cut(uv, vu),
            Self::Unit(tree) => tree.cut(uv, vu),
        }
    }

    fn connected(&self, u: NodeId, v: NodeId) -> bool {
        match self {
            Self::Values(tree) => tree.is_connected(u, v),
            Self::Unit(tree) => tree.is_connected(u, v),
        }
    }

    fn size(&self, node: NodeId) -> u32 {
        match self {
            Self::Values(tree) => tree.size_of(node),
            Self::Unit(tree) => tree.size_of(node),
        }
    }

    fn vertices(&self, node: NodeId) -> Vec<Vertex> {
        match self {
            Self::Values(tree) => tree.component_of(node),
            Self::Unit(tree) => tree.component_of(node),
        }
    }

    fn fold(&self, node: NodeId) -> M {
        match self {
            Self::Values(tree) => tree.fold(node),
            Self::Unit(_) => unreachable!("fold is only available in level zero"),
        }
    }

    fn set_tree_flag(&mut self, node: NodeId, value: bool) {
        match self {
            Self::Values(tree) => tree.set_has_tree_edge(node, value),
            Self::Unit(tree) => tree.set_has_tree_edge(node, value),
        }
    }

    fn set_nontree_flag(&mut self, node: NodeId, value: bool) {
        match self {
            Self::Values(tree) => tree.set_has_nontree_edge(node, value),
            Self::Unit(tree) => tree.set_has_nontree_edge(node, value),
        }
    }
}

#[derive(Copy, Clone, Default)]
struct SideLinks {
    prev: Option<LinkRef>,
    next: Option<LinkRef>,
}

#[derive(Copy, Clone, Default)]
struct EdgeLinks {
    tree: [SideLinks; 2],
    nontree: [SideLinks; 2],
}

#[derive(Copy, Clone, Default)]
struct IncidentLists {
    tree: Option<LinkRef>,
    nontree: Option<LinkRef>,
}

#[derive(Copy, Clone, Debug)]
struct LinkRef {
    edge: EdgeId,
    side: u8,
}

struct VertexData {
    nodes: [Option<NodeId>; MAX_LEVELS],
    lists: [IncidentLists; MAX_LEVELS],
}

impl VertexData {
    fn new() -> Self {
        Self {
            nodes: [None; MAX_LEVELS],
            lists: [IncidentLists::default(); MAX_LEVELS],
        }
    }
}

struct EdgeData {
    u: Vertex,
    v: Vertex,
    level: usize,
    is_tree: bool,
    half_edges: [Option<(NodeId, NodeId)>; MAX_LEVELS],
    links: [EdgeLinks; MAX_LEVELS],
}

/// A fully dynamic connectivity structure using the HDT hierarchy of spanning forests.
pub struct DynamicGraph<M: Monoid, A: Allocator + Clone = Global> {
    alloc: A,
    vertices: SlotVec<VertexData, usize, A>,
    edges: SlotVec<EdgeData, usize, A>,
    forests: Vec<Option<Forest<M, A>>>,
}

impl<M: Monoid, A: Allocator + Clone + Default> Default for DynamicGraph<M, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Monoid, A: Allocator + Clone + Default> DynamicGraph<M, A> {
    pub fn new() -> Self {
        Self::new_in(A::default())
    }
}

impl<M: Monoid, A: Allocator + Clone> DynamicGraph<M, A> {
    pub fn new_in(alloc: A) -> Self {
        let mut forests = (0..MAX_LEVELS).map(|_| None).collect::<Vec<_>>();
        forests[0] = Some(Forest::Values(EulerTourTree::new_in(alloc.clone())));
        Self {
            alloc: alloc.clone(),
            vertices: SlotVec::new_in(alloc.clone()),
            edges: SlotVec::new_in(alloc.clone()),
            forests,
        }
    }

    pub fn component_of(&self, vertex: Vertex) -> std::vec::Vec<Vertex> {
        self.forest(0).vertices(self.node(vertex, 0))
    }

    fn ensure_level(&mut self, level: usize) {
        if self.forests[level].is_some() {
            return;
        }
        let mut forest = Forest::Unit(EulerTourTree::new_in(self.alloc.clone()));
        let vertices = self
            .vertices
            .iter()
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        for index in vertices {
            let index = u32::try_from(index).expect("vertex capacity exceeded");
            let vertex = Vertex::new(index).expect("vertex capacity exceeded");
            let node = forest.new_vertex(vertex, M::identity());
            self.vertices.get_mut(index as usize).unwrap().nodes[level] = Some(node);
        }
        self.forests[level] = Some(forest);
    }

    pub fn insert_vertex(&mut self, value: M) -> Vertex {
        let forests = &mut self.forests;
        let (_, vertex) = self.vertices.push_with(|index| {
            let index = u32::try_from(index).expect("vertex capacity exceeded");
            let vertex = Vertex::new(index).expect("vertex capacity exceeded");
            let mut data = VertexData::new();
            for level in 0..MAX_LEVELS {
                if let Some(forest) = forests[level].as_mut() {
                    data.nodes[level] = Some(forest.new_vertex(vertex, value.clone()));
                }
            }
            (data, vertex)
        });
        vertex
    }

    pub fn remove_vertex(&mut self, vertex: Vertex) {
        self.vertex(vertex);
        let mut incident = Vec::new();
        for lists in &self.vertex(vertex).lists {
            for mut cursor in [lists.tree, lists.nontree] {
                while let Some(reference) = cursor {
                    incident.push(reference.edge);
                    cursor = self
                        .side_links(reference, self.edge(reference.edge).level)
                        .next;
                }
            }
        }
        incident.sort_unstable();
        incident.dedup();
        for edge in incident {
            self.remove_edge(edge);
        }

        let nodes = self.vertex(vertex).nodes;
        for level in 0..MAX_LEVELS {
            if let (Some(forest), Some(node)) = (self.forests[level].as_mut(), nodes[level]) {
                forest.free_vertex(node);
            }
        }
        self.vertices
            .remove(vertex.get() as usize)
            .expect("invalid or removed vertex");
    }

    pub fn insert_edge(&mut self, u: Vertex, v: Vertex) -> EdgeId {
        self.vertex(u);
        self.vertex(v);
        let id = self.alloc_edge(EdgeData {
            u,
            v,
            level: 0,
            is_tree: false,
            half_edges: [None; MAX_LEVELS],
            links: [EdgeLinks::default(); MAX_LEVELS],
        });
        let joins_components = u != v && !self.is_connected(u, v);
        if joins_components {
            self.make_tree_edge(id);
        } else {
            self.attach_edge(id, false);
        }
        id
    }

    pub fn remove_edge(&mut self, edge: EdgeId) {
        self.edge(edge);
        if self.edge(edge).is_tree {
            self.remove_tree_edge(edge);
        } else {
            self.detach_edge(edge, false);
        }
        self.edges
            .remove(edge.get() as usize)
            .expect("invalid or removed edge");
    }

    pub fn is_connected(&self, u: Vertex, v: Vertex) -> bool {
        let u_node = self.node(u, 0);
        let v_node = self.node(v, 0);
        self.forest(0).connected(u_node, v_node)
    }

    pub fn is_bridge(&mut self, edge: EdgeId) -> bool {
        let data = self.edge(edge);
        if !data.is_tree || data.u == data.v {
            return false;
        }
        let u = data.u;
        let v = data.v;
        self.remove_tree_edge(edge);
        let bridge = !self.is_connected(u, v);
        // Reinsert the same record and ID; the temporary deletion can rebalance levels.
        let data = self.edge_mut(edge);
        data.level = 0;
        data.is_tree = false;
        data.half_edges = [None; MAX_LEVELS];
        data.links = [EdgeLinks::default(); MAX_LEVELS];
        if u != v && !self.is_connected(u, v) {
            self.make_tree_edge(edge);
        } else {
            self.attach_edge(edge, false);
        }
        bridge
    }

    pub fn fold(&self, vertex: Vertex) -> M {
        self.forest(0).fold(self.node(vertex, 0))
    }

    fn alloc_edge(&mut self, edge: EdgeData) -> EdgeId {
        let (_, edge_id) = self.edges.push_with(|index| {
            let index = u32::try_from(index).expect("edge capacity exceeded");
            let edge_id = EdgeId::new(index).expect("edge capacity exceeded");
            (edge, edge_id)
        });
        edge_id
    }

    fn make_tree_edge(&mut self, edge: EdgeId) {
        let level = self.edge(edge).level;
        self.attach_edge(edge, true);
        let (u, v) = (self.edge(edge).u, self.edge(edge).v);
        for forest_level in 0..=level {
            let u_node = self.node(u, forest_level);
            let v_node = self.node(v, forest_level);
            let halves = self.forests[forest_level]
                .as_mut()
                .unwrap()
                .link(u_node, v_node);
            self.edge_mut(edge).half_edges[forest_level] = Some(halves);
        }
    }

    fn remove_tree_edge(&mut self, edge: EdgeId) {
        let level = self.edge(edge).level;
        self.detach_edge(edge, true);
        for forest_level in 0..=level {
            if let Some((uv, vu)) = self.edge_mut(edge).half_edges[forest_level].take() {
                self.forests[forest_level].as_mut().unwrap().cut(uv, vu);
            }
        }

        // Repair each forest from the deleted edge's level down, promoting smaller-side edges.
        for current_level in (0..=level).rev() {
            let (u, v) = (self.edge(edge).u, self.edge(edge).v);
            let u_node = self.node(u, current_level);
            let v_node = self.node(v, current_level);
            if self.forests[current_level]
                .as_ref()
                .unwrap()
                .connected(u_node, v_node)
            {
                continue;
            }
            let u_size = self.forests[current_level].as_ref().unwrap().size(u_node);
            let v_size = self.forests[current_level].as_ref().unwrap().size(v_node);
            let smaller_node = if u_size <= v_size { u_node } else { v_node };
            let vertices = self.forests[current_level]
                .as_ref()
                .unwrap()
                .vertices(smaller_node);

            if current_level + 1 < MAX_LEVELS {
                self.ensure_level(current_level + 1);
                for vertex in &vertices {
                    while let Some(reference) = self.vertex(*vertex).lists[current_level].tree {
                        let promoted = reference.edge;
                        self.move_edge_level(promoted, current_level + 1, true);
                        let (a, b) = (self.edge(promoted).u, self.edge(promoted).v);
                        let a_node = self.node(a, current_level + 1);
                        let b_node = self.node(b, current_level + 1);
                        let halves = self.forests[current_level + 1]
                            .as_mut()
                            .unwrap()
                            .link(a_node, b_node);
                        self.edge_mut(promoted).half_edges[current_level + 1] = Some(halves);
                    }
                }
            }

            let mut candidates = Vec::new();
            for vertex in &vertices {
                let mut cursor = self.vertex(*vertex).lists[current_level].nontree;
                while let Some(reference) = cursor {
                    candidates.push(reference.edge);
                    cursor = self.side_links(reference, current_level).next;
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            for candidate in candidates {
                if self.edges.get(candidate.get() as usize).is_none()
                    || self.edge(candidate).level != current_level
                    || self.edge(candidate).is_tree
                {
                    continue;
                }
                let (a, b) = (self.edge(candidate).u, self.edge(candidate).v);
                let a_node = self.node(a, current_level);
                let b_node = self.node(b, current_level);
                if !self.forests[current_level]
                    .as_ref()
                    .unwrap()
                    .connected(a_node, b_node)
                {
                    self.detach_edge(candidate, false);
                    self.edge_mut(candidate).is_tree = true;
                    self.attach_edge(candidate, true);
                    for forest_level in 0..=current_level {
                        let a_node = self.node(a, forest_level);
                        let b_node = self.node(b, forest_level);
                        let halves = self.forests[forest_level]
                            .as_mut()
                            .unwrap()
                            .link(a_node, b_node);
                        self.edge_mut(candidate).half_edges[forest_level] = Some(halves);
                    }
                    return;
                }
                if current_level + 1 < MAX_LEVELS {
                    self.move_edge_level(candidate, current_level + 1, false);
                }
            }
        }
    }

    fn move_edge_level(&mut self, edge: EdgeId, to: usize, is_tree: bool) {
        self.detach_edge(edge, is_tree);
        self.edge_mut(edge).level = to;
        self.attach_edge(edge, is_tree);
    }

    fn attach_edge(&mut self, edge: EdgeId, is_tree: bool) {
        let level = self.edge(edge).level;
        let (u, v) = (self.edge(edge).u, self.edge(edge).v);
        let count = if u == v { 1 } else { 2 };
        for side in 0..count {
            let vertex = if side == 0 { u } else { v };
            let old_head = if is_tree {
                self.vertex(vertex).lists[level].tree
            } else {
                self.vertex(vertex).lists[level].nontree
            };
            let reference = LinkRef {
                edge,
                side: side as u8,
            };
            self.set_side_links(
                reference,
                level,
                is_tree,
                SideLinks {
                    prev: None,
                    next: old_head,
                },
            );
            if let Some(old) = old_head {
                let mut links = self.side_links(old, level);
                links.prev = Some(reference);
                self.set_side_links(old, level, is_tree, links);
            }
            let lists = &mut self.vertex_mut(vertex).lists[level];
            if is_tree {
                lists.tree = Some(reference);
            } else {
                lists.nontree = Some(reference);
            }
            if old_head.is_none() {
                let node = self.node(vertex, level);
                if is_tree {
                    self.forests[level]
                        .as_mut()
                        .unwrap()
                        .set_tree_flag(node, true);
                } else {
                    self.forests[level]
                        .as_mut()
                        .unwrap()
                        .set_nontree_flag(node, true);
                }
            }
        }
        self.edge_mut(edge).is_tree = is_tree;
    }

    fn detach_edge(&mut self, edge: EdgeId, is_tree: bool) {
        let level = self.edge(edge).level;
        let (u, v) = (self.edge(edge).u, self.edge(edge).v);
        let count = if u == v { 1 } else { 2 };
        for side in 0..count {
            let reference = LinkRef {
                edge,
                side: side as u8,
            };
            let links = self.side_links(reference, level);
            let vertex = if side == 0 { u } else { v };
            if let Some(prev) = links.prev {
                let mut previous = self.side_links(prev, level);
                previous.next = links.next;
                self.set_side_links(prev, level, is_tree, previous);
            } else {
                let lists = &mut self.vertex_mut(vertex).lists[level];
                if is_tree {
                    lists.tree = links.next;
                } else {
                    lists.nontree = links.next;
                }
            }
            if let Some(next) = links.next {
                let mut following = self.side_links(next, level);
                following.prev = links.prev;
                self.set_side_links(next, level, is_tree, following);
            }
            self.set_side_links(reference, level, is_tree, SideLinks::default());
            let empty = if is_tree {
                self.vertex(vertex).lists[level].tree.is_none()
            } else {
                self.vertex(vertex).lists[level].nontree.is_none()
            };
            if empty {
                let node = self.node(vertex, level);
                if is_tree {
                    self.forests[level]
                        .as_mut()
                        .unwrap()
                        .set_tree_flag(node, false);
                } else {
                    self.forests[level]
                        .as_mut()
                        .unwrap()
                        .set_nontree_flag(node, false);
                }
            }
        }
    }

    fn side_links(&self, reference: LinkRef, level: usize) -> SideLinks {
        let links = &self.edge(reference.edge).links[level];
        if self.edge(reference.edge).is_tree {
            links.tree[reference.side as usize]
        } else {
            links.nontree[reference.side as usize]
        }
    }

    fn set_side_links(
        &mut self,
        reference: LinkRef,
        level: usize,
        is_tree: bool,
        value: SideLinks,
    ) {
        let links = &mut self.edge_mut(reference.edge).links[level];
        if is_tree {
            links.tree[reference.side as usize] = value;
        } else {
            links.nontree[reference.side as usize] = value;
        }
    }

    fn forest(&self, level: usize) -> &Forest<M, A> {
        self.forests[level]
            .as_ref()
            .expect("unallocated forest level")
    }

    fn node(&self, vertex: Vertex, level: usize) -> NodeId {
        self.vertex(vertex).nodes[level].expect("missing forest vertex")
    }

    fn vertex(&self, vertex: Vertex) -> &VertexData {
        self.vertices
            .get(vertex.get() as usize)
            .expect("invalid or removed vertex")
    }

    fn vertex_mut(&mut self, vertex: Vertex) -> &mut VertexData {
        self.vertices
            .get_mut(vertex.get() as usize)
            .expect("invalid or removed vertex")
    }

    fn edge(&self, edge: EdgeId) -> &EdgeData {
        self.edges
            .get(edge.get() as usize)
            .expect("invalid or removed edge")
    }

    fn edge_mut(&mut self, edge: EdgeId) -> &mut EdgeData {
        self.edges
            .get_mut(edge.get() as usize)
            .expect("invalid or removed edge")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Sum(u64);

    impl Monoid for Sum {
        fn identity() -> Self {
            Self(0)
        }

        fn combine(&self, other: &Self) -> Self {
            Self(self.0 + other.0)
        }
    }

    fn sorted_component(graph: &DynamicGraph<Sum>, vertex: Vertex) -> Vec<u32> {
        let mut result = graph
            .component_of(vertex)
            .into_iter()
            .map(Vertex::get)
            .collect::<Vec<_>>();
        result.sort_unstable();
        result
    }

    #[test]
    fn connectivity_and_bridge_replacement() {
        let mut graph = DynamicGraph::<Sum>::new();
        let vertices = (0..4)
            .map(|index| graph.insert_vertex(Sum(index as u64 + 1)))
            .collect::<Vec<_>>();
        let ab = graph.insert_edge(vertices[0], vertices[1]);
        let bc = graph.insert_edge(vertices[1], vertices[2]);
        let cd = graph.insert_edge(vertices[2], vertices[3]);
        let ac = graph.insert_edge(vertices[0], vertices[2]);

        assert!(graph.is_connected(vertices[0], vertices[3]));
        assert!(!graph.is_bridge(ab));
        assert!(!graph.is_bridge(bc));
        assert!(graph.is_bridge(cd));
        assert!(graph.is_connected(vertices[0], vertices[3]));

        graph.remove_edge(ac);
        assert!(graph.is_bridge(ab));
        graph.remove_edge(bc);
        assert!(!graph.is_connected(vertices[0], vertices[3]));
        assert_eq!(sorted_component(&graph, vertices[0]), vec![0, 1]);
    }

    #[test]
    fn self_loops_and_parallel_edges_are_handled() {
        let mut graph = DynamicGraph::<Sum>::new();
        let a = graph.insert_vertex(Sum(1));
        let b = graph.insert_vertex(Sum(2));
        let loop_edge = graph.insert_edge(a, a);
        let first = graph.insert_edge(a, b);
        let second = graph.insert_edge(a, b);

        assert!(!graph.is_bridge(loop_edge));
        assert!(!graph.is_bridge(first));
        assert!(!graph.is_bridge(second));
        graph.remove_edge(loop_edge);
        graph.remove_edge(first);
        assert!(graph.is_connected(a, b));
        assert!(graph.is_bridge(second));
        graph.remove_edge(second);
        assert!(!graph.is_connected(a, b));
    }

    #[test]
    fn remove_vertex_frees_its_incident_edges_and_slot() {
        let mut graph = DynamicGraph::<Sum>::new();
        let a = graph.insert_vertex(Sum(1));
        let b = graph.insert_vertex(Sum(2));
        let c = graph.insert_vertex(Sum(3));
        graph.insert_edge(a, b);
        graph.insert_edge(b, c);
        graph.insert_edge(b, b);
        graph.remove_vertex(b);

        assert!(!graph.is_connected(a, c));
        let reused = graph.insert_vertex(Sum(9));
        assert_eq!(reused, b);
        assert_eq!(graph.fold(reused), Sum(9));
        assert!(!graph.is_connected(a, reused));
    }

    #[test]
    fn component_members_and_monoid_fold() {
        let mut graph = DynamicGraph::<Sum>::new();
        let vertices = (0..5)
            .map(|index| graph.insert_vertex(Sum(index as u64 + 1)))
            .collect::<Vec<_>>();
        graph.insert_edge(vertices[0], vertices[2]);
        graph.insert_edge(vertices[2], vertices[4]);
        graph.insert_edge(vertices[1], vertices[3]);

        assert_eq!(sorted_component(&graph, vertices[0]), vec![0, 2, 4]);
        assert_eq!(sorted_component(&graph, vertices[3]), vec![1, 3]);
        assert_eq!(graph.fold(vertices[4]), Sum(9));
    }

    #[test]
    fn deletion_sequences_match_a_small_graph_oracle() {
        let mut graph = DynamicGraph::<Sum>::new();
        let vertices = (0..7)
            .map(|index| graph.insert_vertex(Sum(index as u64)))
            .collect::<Vec<_>>();
        let mut edges = Vec::<(EdgeId, usize, usize, bool)>::new();
        let mut state = 0x1234_5678u32;

        for step in 0..160 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if edges.iter().any(|edge| edge.3) && state % 4 == 0 {
                let active = edges
                    .iter()
                    .enumerate()
                    .filter(|(_, edge)| edge.3)
                    .map(|(index, _)| index)
                    .collect::<Vec<_>>();
                let index = active[state as usize % active.len()];
                graph.remove_edge(edges[index].0);
                edges[index].3 = false;
            } else {
                let u = (state as usize >> 3) % vertices.len();
                let v = (state as usize >> 11) % vertices.len();
                let id = graph.insert_edge(vertices[u], vertices[v]);
                edges.push((id, u, v, true));
            }

            for source in 0..vertices.len() {
                let reachable = oracle_reachable(vertices.len(), &edges, source, None);
                let mut expected = reachable
                    .iter()
                    .enumerate()
                    .filter_map(|(index, yes)| yes.then_some(index as u32))
                    .collect::<Vec<_>>();
                let mut actual = graph
                    .component_of(vertices[source])
                    .into_iter()
                    .map(Vertex::get)
                    .collect::<Vec<_>>();
                expected.sort_unstable();
                actual.sort_unstable();
                assert_eq!(actual, expected, "component mismatch at step {step}");
                for target in 0..vertices.len() {
                    assert_eq!(
                        graph.is_connected(vertices[source], vertices[target]),
                        reachable[target],
                        "connectivity mismatch at step {step}"
                    );
                }
            }

            for (index, (id, u, v, active)) in edges.iter().copied().enumerate() {
                if active {
                    let bridge = !oracle_reachable(vertices.len(), &edges, u, Some(index))[v];
                    assert_eq!(
                        graph.is_bridge(id),
                        bridge,
                        "bridge mismatch at step {step}"
                    );
                }
            }
        }
    }

    fn oracle_reachable(
        vertex_count: usize,
        edges: &[(EdgeId, usize, usize, bool)],
        source: usize,
        excluded: Option<usize>,
    ) -> Vec<bool> {
        let mut seen = vec![false; vertex_count];
        let mut queue = vec![source];
        seen[source] = true;
        while let Some(current) = queue.pop() {
            for (index, (_, u, v, active)) in edges.iter().enumerate() {
                if !active || Some(index) == excluded {
                    continue;
                }
                let neighbor = if *u == current {
                    Some(*v)
                } else if *v == current {
                    Some(*u)
                } else {
                    None
                };
                if let Some(neighbor) = neighbor.filter(|neighbor| !seen[*neighbor]) {
                    seen[neighbor] = true;
                    queue.push(neighbor);
                }
            }
        }
        seen
    }
}
