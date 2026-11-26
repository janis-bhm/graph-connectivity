use std::alloc::{Allocator, Global};

use foundation::{collections::slotvec::SlotVec, num::NonMaxU32};

use crate::{EdgeId, EulerTourTree, Monoid, NodeId, Vertex};

const MAX_LEVELS: usize = 24;

struct UnionFind {
    parents: Vec<usize>,
    sizes: Vec<usize>,
}

fn reserve_slotvec<T, A: Allocator>(
    slots: &mut SlotVec<T, usize, A>,
    capacity: usize,
    mut item: impl FnMut() -> T,
) {
    for _ in 0..capacity {
        slots.push(item());
    }
    // Removing in reverse keeps the free list empty and preserves the reserved allocation.
    for index in (0..capacity).rev() {
        slots
            .remove(index)
            .expect("newly reserved slot must be occupied");
    }
}

impl UnionFind {
    fn new(vertices: usize) -> Self {
        Self {
            parents: (0..vertices).collect(),
            sizes: vec![1; vertices],
        }
    }

    fn find(&mut self, vertex: usize) -> usize {
        if self.parents[vertex] != vertex {
            self.parents[vertex] = self.find(self.parents[vertex]);
        }
        self.parents[vertex]
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let mut a_root = self.find(a);
        let mut b_root = self.find(b);
        if a_root == b_root {
            return false;
        }
        if self.sizes[a_root] < self.sizes[b_root] {
            std::mem::swap(&mut a_root, &mut b_root);
        }
        self.parents[b_root] = a_root;
        self.sizes[a_root] += self.sizes[b_root];
        true
    }
}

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

    fn set_build_flag(&mut self, node: NodeId, value: bool, is_tree: bool) {
        match self {
            Self::Values(tree) => tree.set_edge_flag_without_update(node, value, is_tree),
            Self::Unit(tree) => tree.set_edge_flag_without_update(node, value, is_tree),
        }
    }

    fn alloc_tour_edge_node(&mut self) -> NodeId {
        match self {
            Self::Values(tree) => tree.alloc_tour_edge_node(),
            Self::Unit(tree) => tree.alloc_tour_edge_node(),
        }
    }

    fn build_tour_from_slice(&mut self, nodes: &[NodeId]) {
        match self {
            Self::Values(tree) => tree.build_tour_from_slice(nodes),
            Self::Unit(tree) => tree.build_tour_from_slice(nodes),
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
struct LinkRef(NonMaxU32);

impl LinkRef {
    fn new(edge: EdgeId, side: usize) -> Self {
        assert!(edge.get() < (u32::MAX >> 1));
        let packed = (edge.get() << 1) | (side as u32 & 1);
        Self(NonMaxU32::new(packed).expect("packed edge reference cannot be the max value"))
    }

    fn edge(self) -> EdgeId {
        EdgeId::new(self.0.get() >> 1).expect("packed edge ID must be valid")
    }

    fn side(self) -> usize {
        (self.0.get() & 1) as usize
    }
}

const _: () = assert!(std::mem::size_of::<Option<LinkRef>>() == std::mem::size_of::<u32>());

struct EdgeData {
    u: Vertex,
    v: Vertex,
    level: u8,
    is_tree: bool,
    links: EdgeLinks,
}

struct LevelForest<M: Monoid, A: Allocator> {
    forest: Forest<M, A>,
    vertex_nodes: Vec<Option<NodeId>, A>,
    vertex_lists: Vec<IncidentLists, A>,
    half_edges: Vec<Option<(NodeId, NodeId)>, A>,
}

impl<M: Monoid, A: Allocator + Clone> LevelForest<M, A> {
    fn new(forest: Forest<M, A>, alloc: A) -> Self {
        Self::with_capacity(forest, alloc, 0, 0)
    }

    fn with_capacity(forest: Forest<M, A>, alloc: A, vertices: usize, edges: usize) -> Self {
        Self {
            forest,
            vertex_nodes: Vec::with_capacity_in(vertices, alloc.clone()),
            vertex_lists: Vec::with_capacity_in(vertices, alloc.clone()),
            half_edges: Vec::with_capacity_in(edges, alloc),
        }
    }
}

impl<M: Monoid, A: Allocator> std::ops::Deref for LevelForest<M, A> {
    type Target = Forest<M, A>;

    fn deref(&self) -> &Self::Target {
        &self.forest
    }
}

impl<M: Monoid, A: Allocator> std::ops::DerefMut for LevelForest<M, A> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.forest
    }
}

/// A fully dynamic connectivity structure using the HDT hierarchy of spanning forests.
pub struct DynamicGraph<M: Monoid, A: Allocator + Clone = Global> {
    alloc: A,
    vertices: SlotVec<(), usize, A>,
    edges: SlotVec<EdgeData, usize, A>,
    forests: Vec<Option<LevelForest<M, A>>>,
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

    pub fn with_capacity(vertices: usize, edges: usize) -> Self {
        Self::with_capacity_in(vertices, edges, A::default())
    }
}

impl<M: Monoid, A: Allocator + Clone> DynamicGraph<M, A> {
    pub fn new_in(alloc: A) -> Self {
        Self::with_capacity_in(0, 0, alloc)
    }

    pub fn with_capacity_in(vertices: usize, edges: usize, alloc: A) -> Self {
        let mut forests = (0..MAX_LEVELS).map(|_| None).collect::<Vec<_>>();
        let tour_capacity =
            vertices.saturating_add(edges.min(vertices.saturating_sub(1)).saturating_mul(2));
        forests[0] = Some(LevelForest::with_capacity(
            Forest::Values(EulerTourTree::with_capacity_in(
                tour_capacity,
                alloc.clone(),
            )),
            alloc.clone(),
            vertices,
            edges,
        ));
        let mut vertex_slots = SlotVec::new_in(alloc.clone());
        reserve_slotvec(&mut vertex_slots, vertices, || ());
        let mut edge_slots = SlotVec::new_in(alloc.clone());
        reserve_slotvec(&mut edge_slots, edges, || EdgeData {
            u: Vertex::new(0).expect("zero is a valid vertex ID"),
            v: Vertex::new(0).expect("zero is a valid vertex ID"),
            level: 0,
            is_tree: false,
            links: EdgeLinks::default(),
        });
        Self {
            alloc: alloc.clone(),
            vertices: vertex_slots,
            edges: edge_slots,
            forests,
        }
    }

    pub fn from_graph(
        values: impl IntoIterator<Item = M>,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> (Self, Vec<Vertex>, Vec<EdgeId>)
    where
        A: Default,
    {
        Self::from_graph_in(values, edges, A::default())
    }

    pub fn from_graph_in(
        values: impl IntoIterator<Item = M>,
        edges: impl IntoIterator<Item = (usize, usize)>,
        alloc: A,
    ) -> (Self, Vec<Vertex>, Vec<EdgeId>) {
        let values = values.into_iter().collect::<Vec<_>>();
        let edge_pairs = edges.into_iter().collect::<Vec<_>>();
        let mut union_find = UnionFind::new(values.len());
        let mut tree_edges = Vec::with_capacity(edge_pairs.len());
        for &(u, v) in &edge_pairs {
            assert!(
                u < values.len() && v < values.len(),
                "edge endpoint out of range"
            );
            tree_edges.push(u != v && union_find.union(u, v));
        }

        let mut graph = Self::with_capacity_in(values.len(), edge_pairs.len(), alloc);
        let mut vertices = Vec::with_capacity(values.len());
        {
            let level_zero = graph.forests[0].as_mut().unwrap();
            for (index, value) in values.into_iter().enumerate() {
                let vertex = Vertex::new(u32::try_from(index).expect("vertex capacity exceeded"))
                    .expect("vertex capacity exceeded");
                let (_, stored) = graph.vertices.push_with(|_| ((), vertex));
                debug_assert_eq!(stored, vertex);
                let node = level_zero.new_vertex(vertex, value);
                level_zero.vertex_nodes.push(Some(node));
                level_zero.vertex_lists.push(IncidentLists::default());
                vertices.push(vertex);
            }
        }

        let mut edge_ids = Vec::with_capacity(edge_pairs.len());
        let mut adjacency = vec![Vec::<(usize, EdgeId)>::new(); vertices.len()];
        for ((u, v), is_tree) in edge_pairs.into_iter().zip(tree_edges) {
            let u = vertices[u];
            let v = vertices[v];
            let edge = graph.alloc_edge(EdgeData {
                u,
                v,
                level: 0,
                is_tree,
                links: EdgeLinks::default(),
            });
            edge_ids.push(edge);
            if is_tree {
                adjacency[u.get() as usize].push((v.get() as usize, edge));
                adjacency[v.get() as usize].push((u.get() as usize, edge));
                let first = graph.forests[0].as_mut().unwrap().alloc_tour_edge_node();
                let second = graph.forests[0].as_mut().unwrap().alloc_tour_edge_node();
                graph.set_tree_half_edges(edge, 0, (first, second));
            }
        }

        // Build level-zero incident lists and own flags without triggering incremental updates.
        for &edge in &edge_ids {
            let is_tree = graph.edge(edge).is_tree;
            let (u, v) = (graph.edge(edge).u, graph.edge(edge).v);
            let count = if u == v { 1 } else { 2 };
            for side in 0..count {
                let vertex = if side == 0 { u } else { v };
                let head = if is_tree {
                    graph.vertex_lists(vertex, 0).tree
                } else {
                    graph.vertex_lists(vertex, 0).nontree
                };
                let reference = LinkRef::new(edge, side);
                graph.set_side_links(
                    reference,
                    is_tree,
                    SideLinks {
                        prev: None,
                        next: head,
                    },
                );
                if let Some(head) = head {
                    let mut links = graph.side_links(head);
                    links.prev = Some(reference);
                    graph.set_side_links(head, is_tree, links);
                }
                let lists = graph.vertex_lists_mut(vertex, 0);
                if is_tree {
                    lists.tree = Some(reference);
                } else {
                    lists.nontree = Some(reference);
                }
                if head.is_none() {
                    let node = graph.node(vertex, 0);
                    graph.forests[0]
                        .as_mut()
                        .unwrap()
                        .set_build_flag(node, true, is_tree);
                }
            }
        }

        // Iterative DFS emits the cyclic Euler sequence for each spanning-tree component.
        let mut visited = vec![false; vertices.len()];
        for root in 0..vertices.len() {
            if visited[root] {
                continue;
            }
            visited[root] = true;
            let root_node = graph.node(vertices[root], 0);
            let mut tour = vec![root_node];
            let mut frames = vec![(root, 0usize, None::<NodeId>)];
            while let Some((vertex, next, _)) = frames.last_mut() {
                if *next == adjacency[*vertex].len() {
                    let (_, _, return_node) = frames.pop().unwrap();
                    if let Some(return_node) = return_node {
                        tour.push(return_node);
                    }
                    continue;
                }
                let (neighbor, edge) = adjacency[*vertex][*next];
                *next += 1;
                if visited[neighbor] {
                    continue;
                }
                visited[neighbor] = true;
                let (first, second) =
                    graph.forests[0].as_ref().unwrap().half_edges[edge.get() as usize].unwrap();
                let data = graph.edge(edge);
                let (outward, inward) = if data.u.get() as usize == *vertex {
                    (first, second)
                } else {
                    (second, first)
                };
                tour.push(outward);
                tour.push(graph.node(vertices[neighbor], 0));
                frames.push((neighbor, 0, Some(inward)));
            }
            graph.forests[0]
                .as_mut()
                .unwrap()
                .build_tour_from_slice(&tour);
        }

        (graph, vertices, edge_ids)
    }

    pub fn component_of(&self, vertex: Vertex) -> std::vec::Vec<Vertex> {
        self.forest(0).vertices(self.node(vertex, 0))
    }

    fn ensure_level(&mut self, level: usize) {
        if self.forests[level].is_some() {
            return;
        }
        self.forests[level] = Some(LevelForest::new(
            Forest::Unit(EulerTourTree::new_in(self.alloc.clone())),
            self.alloc.clone(),
        ));
    }

    pub fn insert_vertex(&mut self, value: M) -> Vertex {
        let (_, vertex) = self.vertices.push_with(|index| {
            let index = u32::try_from(index).expect("vertex capacity exceeded");
            let vertex = Vertex::new(index).expect("vertex capacity exceeded");
            ((), vertex)
        });
        for level in 0..MAX_LEVELS {
            if self.forests[level].is_some() {
                self.ensure_vertex_level(vertex, level, value.clone());
            }
        }
        vertex
    }

    pub fn remove_vertex(&mut self, vertex: Vertex) {
        self.vertex(vertex);
        let mut incident = Vec::new();
        for level in 0..MAX_LEVELS {
            if self.forests[level]
                .as_ref()
                .and_then(|forest| forest.vertex_lists.get(vertex.get() as usize))
                .is_none()
            {
                continue;
            }
            let lists = self.vertex_lists(vertex, level);
            for mut cursor in [lists.tree, lists.nontree] {
                while let Some(reference) = cursor {
                    incident.push(reference.edge());
                    cursor = self.side_links(reference).next;
                }
            }
        }
        incident.sort_unstable();
        incident.dedup();
        for edge in incident {
            self.remove_edge(edge);
        }

        for forest in self.forests.iter_mut().flatten() {
            let node = forest
                .vertex_nodes
                .get_mut(vertex.get() as usize)
                .and_then(Option::take);
            if let Some(node) = node {
                forest.free_vertex(node);
                forest.vertex_lists[vertex.get() as usize] = IncidentLists::default();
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
            links: EdgeLinks::default(),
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
        data.links = EdgeLinks::default();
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
        let level = usize::from(self.edge(edge).level);
        self.attach_edge(edge, true);
        let (u, v) = (self.edge(edge).u, self.edge(edge).v);
        for forest_level in 0..=level {
            self.ensure_vertex_level(u, forest_level, M::identity());
            self.ensure_vertex_level(v, forest_level, M::identity());
            let u_node = self.node(u, forest_level);
            let v_node = self.node(v, forest_level);
            let halves = self.forests[forest_level]
                .as_mut()
                .unwrap()
                .link(u_node, v_node);
            self.set_tree_half_edges(edge, forest_level, halves);
        }
    }

    fn remove_tree_edge(&mut self, edge: EdgeId) {
        let level = usize::from(self.edge(edge).level);
        self.detach_edge(edge, true);
        for forest_level in 0..=level {
            if let Some((uv, vu)) = self.take_tree_half_edges(edge, forest_level) {
                self.forests[forest_level].as_mut().unwrap().cut(uv, vu);
            }
        }
        self.edge_mut(edge).is_tree = false;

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
                    while let Some(reference) = self.vertex_lists(*vertex, current_level).tree {
                        let promoted = reference.edge();
                        self.move_edge_level(promoted, current_level + 1, true);
                        let (a, b) = (self.edge(promoted).u, self.edge(promoted).v);
                        self.ensure_vertex_level(a, current_level + 1, M::identity());
                        self.ensure_vertex_level(b, current_level + 1, M::identity());
                        let a_node = self.node(a, current_level + 1);
                        let b_node = self.node(b, current_level + 1);
                        let halves = self.forests[current_level + 1]
                            .as_mut()
                            .unwrap()
                            .link(a_node, b_node);
                        self.set_tree_half_edges(promoted, current_level + 1, halves);
                    }
                }
            }

            let mut candidates = Vec::new();
            for vertex in &vertices {
                let mut cursor = self.vertex_lists(*vertex, current_level).nontree;
                while let Some(reference) = cursor {
                    candidates.push(reference.edge());
                    cursor = self.side_links(reference).next;
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            for candidate in candidates {
                if self.edges.get(candidate.get() as usize).is_none()
                    || usize::from(self.edge(candidate).level) != current_level
                    || self.edge(candidate).is_tree
                {
                    continue;
                }
                let (a, b) = (self.edge(candidate).u, self.edge(candidate).v);
                self.ensure_vertex_level(a, current_level, M::identity());
                self.ensure_vertex_level(b, current_level, M::identity());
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
                        self.ensure_vertex_level(a, forest_level, M::identity());
                        self.ensure_vertex_level(b, forest_level, M::identity());
                        let a_node = self.node(a, forest_level);
                        let b_node = self.node(b, forest_level);
                        let halves = self.forests[forest_level]
                            .as_mut()
                            .unwrap()
                            .link(a_node, b_node);
                        self.set_tree_half_edges(candidate, forest_level, halves);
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
        self.edge_mut(edge).level = u8::try_from(to).expect("edge level exceeds u8");
        self.attach_edge(edge, is_tree);
    }

    fn attach_edge(&mut self, edge: EdgeId, is_tree: bool) {
        let level = usize::from(self.edge(edge).level);
        let (u, v) = (self.edge(edge).u, self.edge(edge).v);
        self.ensure_vertex_level(u, level, M::identity());
        self.ensure_vertex_level(v, level, M::identity());
        let count = if u == v { 1 } else { 2 };
        for side in 0..count {
            let vertex = if side == 0 { u } else { v };
            let old_head = if is_tree {
                self.vertex_lists(vertex, level).tree
            } else {
                self.vertex_lists(vertex, level).nontree
            };
            let reference = LinkRef::new(edge, side);
            self.set_side_links(
                reference,
                is_tree,
                SideLinks {
                    prev: None,
                    next: old_head,
                },
            );
            if let Some(old) = old_head {
                let mut links = self.side_links(old);
                links.prev = Some(reference);
                self.set_side_links(old, is_tree, links);
            }
            let lists = self.vertex_lists_mut(vertex, level);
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
        let level = usize::from(self.edge(edge).level);
        let (u, v) = (self.edge(edge).u, self.edge(edge).v);
        let count = if u == v { 1 } else { 2 };
        for side in 0..count {
            let reference = LinkRef::new(edge, side);
            let links = self.side_links(reference);
            let vertex = if side == 0 { u } else { v };
            if let Some(prev) = links.prev {
                let mut previous = self.side_links(prev);
                previous.next = links.next;
                self.set_side_links(prev, is_tree, previous);
            } else {
                let lists = self.vertex_lists_mut(vertex, level);
                if is_tree {
                    lists.tree = links.next;
                } else {
                    lists.nontree = links.next;
                }
            }
            if let Some(next) = links.next {
                let mut following = self.side_links(next);
                following.prev = links.prev;
                self.set_side_links(next, is_tree, following);
            }
            self.set_side_links(reference, is_tree, SideLinks::default());
            let empty = if is_tree {
                self.vertex_lists(vertex, level).tree.is_none()
            } else {
                self.vertex_lists(vertex, level).nontree.is_none()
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

    fn set_tree_half_edges(&mut self, edge: EdgeId, level: usize, halves: (NodeId, NodeId)) {
        let half_edges = &mut self.forests[level].as_mut().unwrap().half_edges;
        let index = edge.get() as usize;
        if half_edges.len() <= index {
            half_edges.resize_with(index + 1, || None);
        }
        half_edges[index] = Some(halves);
    }

    fn take_tree_half_edges(&mut self, edge: EdgeId, level: usize) -> Option<(NodeId, NodeId)> {
        self.forests[level]
            .as_mut()?
            .half_edges
            .get_mut(edge.get() as usize)?
            .take()
    }

    fn side_links(&self, reference: LinkRef) -> SideLinks {
        let edge = self.edge(reference.edge());
        if edge.is_tree {
            edge.links.tree[reference.side()]
        } else {
            edge.links.nontree[reference.side()]
        }
    }

    fn set_side_links(&mut self, reference: LinkRef, is_tree: bool, value: SideLinks) {
        let links = &mut self.edge_mut(reference.edge()).links;
        if is_tree {
            links.tree[reference.side()] = value;
        } else {
            links.nontree[reference.side()] = value;
        }
    }

    fn forest(&self, level: usize) -> &Forest<M, A> {
        self.forests[level]
            .as_ref()
            .expect("unallocated forest level")
    }

    fn node(&self, vertex: Vertex, level: usize) -> NodeId {
        self.forests[level]
            .as_ref()
            .and_then(|forest| forest.vertex_nodes.get(vertex.get() as usize))
            .copied()
            .flatten()
            .expect("missing forest vertex")
    }

    fn ensure_vertex_level(&mut self, vertex: Vertex, level: usize, value: M) -> NodeId {
        let index = vertex.get() as usize;
        let forest = self.forests[level]
            .as_mut()
            .expect("unallocated forest level");
        if forest.vertex_nodes.len() <= index {
            forest.vertex_nodes.resize_with(index + 1, || None);
            forest
                .vertex_lists
                .resize_with(index + 1, IncidentLists::default);
        }
        if forest.vertex_nodes[index].is_none() {
            forest.vertex_nodes[index] = Some(forest.new_vertex(vertex, value));
        }
        forest.vertex_nodes[index].unwrap()
    }

    fn vertex_lists(&self, vertex: Vertex, level: usize) -> &IncidentLists {
        self.forests[level]
            .as_ref()
            .and_then(|forest| forest.vertex_lists.get(vertex.get() as usize))
            .expect("missing per-level vertex data")
    }

    fn vertex_lists_mut(&mut self, vertex: Vertex, level: usize) -> &mut IncidentLists {
        self.forests[level]
            .as_mut()
            .and_then(|forest| forest.vertex_lists.get_mut(vertex.get() as usize))
            .expect("missing per-level vertex data")
    }

    fn vertex(&self, vertex: Vertex) {
        self.vertices
            .get(vertex.get() as usize)
            .expect("invalid or removed vertex");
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
    fn bulk_build_matches_incremental_graph_and_mutations() {
        let values = (1..=6).map(Sum).collect::<Vec<_>>();
        let input_edges = vec![(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (3, 4), (5, 5)];
        let (mut bulk, vertices, mut bulk_edges) =
            DynamicGraph::<Sum>::from_graph(values.clone(), input_edges.clone());
        let mut incremental = DynamicGraph::<Sum>::new();
        let incremental_vertices = values
            .into_iter()
            .map(|value| incremental.insert_vertex(value))
            .collect::<Vec<_>>();
        let mut incremental_edges = input_edges
            .into_iter()
            .map(|(u, v)| incremental.insert_edge(incremental_vertices[u], incremental_vertices[v]))
            .collect::<Vec<_>>();
        let mut active_bulk = vec![true; bulk_edges.len()];

        assert_eq!(vertices, incremental_vertices);
        assert_eq!(bulk_edges, incremental_edges);
        assert_graphs_match(
            &mut bulk,
            &mut incremental,
            &vertices,
            &bulk_edges,
            &active_bulk,
        );

        bulk.remove_edge(bulk_edges[5]);
        incremental.remove_edge(incremental_edges[5]);
        active_bulk[5] = false;
        bulk.remove_edge(bulk_edges[2]);
        incremental.remove_edge(incremental_edges[2]);
        active_bulk[2] = false;
        assert_graphs_match(
            &mut bulk,
            &mut incremental,
            &vertices,
            &bulk_edges,
            &active_bulk,
        );

        let bulk_added = bulk.insert_edge(vertices[4], vertices[5]);
        let incremental_added = incremental.insert_edge(vertices[4], vertices[5]);
        assert_eq!(bulk_added, incremental_added);
        bulk_edges.push(bulk_added);
        incremental_edges.push(incremental_added);
        active_bulk.push(true);
        assert_graphs_match(
            &mut bulk,
            &mut incremental,
            &vertices,
            &bulk_edges,
            &active_bulk,
        );

        bulk.remove_edge(bulk_edges[3]);
        incremental.remove_edge(incremental_edges[3]);
        active_bulk[3] = false;
        assert_graphs_match(
            &mut bulk,
            &mut incremental,
            &vertices,
            &bulk_edges,
            &active_bulk,
        );
    }

    fn assert_graphs_match(
        bulk: &mut DynamicGraph<Sum>,
        incremental: &mut DynamicGraph<Sum>,
        vertices: &[Vertex],
        edges: &[EdgeId],
        active: &[bool],
    ) {
        for &u in vertices {
            assert_eq!(bulk.fold(u), incremental.fold(u));
            assert_eq!(sorted_component(bulk, u), sorted_component(incremental, u));
            for &v in vertices {
                assert_eq!(bulk.is_connected(u, v), incremental.is_connected(u, v));
            }
        }
        for (&edge, &is_active) in edges.iter().zip(active) {
            if is_active {
                assert_eq!(bulk.is_bridge(edge), incremental.is_bridge(edge));
            }
        }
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
