use std::alloc::{Allocator, Global};

use foundation::{collections::slotvec::SlotVec, num::NonMaxU32};

use crate::{Monoid, Vertex};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(NonMaxU32);

impl NodeId {
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

#[derive(Copy, Clone, Default)]
struct NodeFlags(u8);

impl NodeFlags {
    const TREE_EDGE: Self = Self(1 << 0);
    const NONTREE_EDGE: Self = Self(1 << 1);
    const SUBTREE_TREE_EDGE: Self = Self(1 << 2);
    const SUBTREE_NONTREE_EDGE: Self = Self(1 << 3);

    fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 != 0
    }

    fn set(&mut self, flag: Self, has: bool) {
        if has {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }
}

struct Node<M> {
    vertex: Option<Vertex>,
    value: M,
    left: Option<NodeId>,
    right: Option<NodeId>,
    parent: Option<NodeId>,
    node_count: u32,
    vertex_count: u32,
    flags: NodeFlags,
    fold: M,
}

/// A treap-backed Euler-tour forest. Each tree is stored as a cyclic tour sequence.
pub struct EulerTourTree<M: Monoid, A: Allocator = Global> {
    nodes: SlotVec<Node<M>, usize, A>,
}

impl<M: Monoid, A: Allocator + Default> Default for EulerTourTree<M, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Monoid, A: Allocator + Default> EulerTourTree<M, A> {
    pub fn new() -> Self {
        Self {
            nodes: SlotVec::default(),
        }
    }
}

impl<M: Monoid, A: Allocator + Clone> EulerTourTree<M, A> {
    pub fn new_in(alloc: A) -> Self {
        Self {
            nodes: SlotVec::new_in(alloc),
        }
    }

    pub fn with_capacity_in(capacity: usize, alloc: A) -> Self {
        let mut tree = Self::new_in(alloc);
        // SlotVec has no reserve operation, so seed and pop slots to retain its allocation.
        let nodes: Vec<_> = (0..capacity)
            .map(|_| tree.alloc_node(None, M::identity()))
            .collect();
        for node in nodes.into_iter().rev() {
            tree.free_node(node);
        }
        tree
    }
}

impl<M: Monoid, A: Allocator> EulerTourTree<M, A> {
    pub(crate) fn alloc_tour_edge_node(&mut self) -> NodeId {
        self.alloc_node(None, M::identity())
    }

    /// Builds the treap for an existing in-order tour in linear time.
    pub(crate) fn build_tour_from_slice(&mut self, nodes: &[NodeId]) {
        if nodes.is_empty() {
            return;
        }

        // A monotone stack constructs the max-priority Cartesian tree in sequence order.
        let mut stack = Vec::with_capacity(nodes.len());
        for &id in nodes {
            {
                let node = self.node_mut(id);
                node.left = None;
                node.right = None;
                node.parent = None;
            }
            let mut last = None;
            while stack
                .last()
                .is_some_and(|&top| Self::priority(top) < Self::priority(id))
            {
                last = stack.pop();
            }
            if let Some(left) = last {
                self.node_mut(id).left = Some(left);
                self.node_mut(left).parent = Some(id);
            }
            if let Some(&parent) = stack.last() {
                self.node_mut(parent).right = Some(id);
                self.node_mut(id).parent = Some(parent);
            }
            stack.push(id);
        }

        let root = stack[0];
        let mut traversal = Vec::with_capacity(nodes.len());
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            traversal.push(id);
            let node = self.node(id);
            if let Some(left) = node.left {
                pending.push(left);
            }
            if let Some(right) = node.right {
                pending.push(right);
            }
        }
        for id in traversal.into_iter().rev() {
            self.update(id);
        }
    }

    pub fn alloc_vertex(&mut self, v: Vertex, value: M) -> NodeId {
        self.alloc_node(Some(v), value)
    }

    /// Frees a vertex node that is the only node in its tour.
    pub fn free_vertex(&mut self, v_node: NodeId) {
        let node = self.node(v_node);
        assert!(node.left.is_none() && node.right.is_none() && node.parent.is_none());
        assert_eq!(node.vertex_count, 1);
        assert!(node.vertex.is_some());
        self.free_node(v_node);
    }

    /// Joins two different trees with a tree edge and returns its directed half-edges.
    pub fn link(&mut self, u_node: NodeId, v_node: NodeId) -> (NodeId, NodeId) {
        assert!(!self.is_connected(u_node, v_node));

        let u_tour = self.reroot(u_node);
        let v_tour = self.reroot(v_node);
        let e_uv = self.alloc_node(None, M::identity());
        let e_vu = self.alloc_node(None, M::identity());

        let joined = self.merge(u_tour, Some(e_uv));
        let joined = self.merge(joined, v_tour);
        self.merge(joined, Some(e_vu));
        (e_uv, e_vu)
    }

    /// Removes a tree edge. The two half-edges must belong to the same linked edge.
    pub fn cut(&mut self, e_uv: NodeId, e_vu: NodeId) {
        assert_ne!(e_uv, e_vu);
        let root = self.root_of(e_uv);
        assert_eq!(root, self.root_of(e_vu));
        assert!(self.node(e_uv).vertex.is_none() && self.node(e_vu).vertex.is_none());

        // Isolate both half-edges. The middle segment is one resulting tour, while
        // the sequence wrapping around the old tour becomes the other.
        let first_rank = self.rank(e_uv);
        let second_rank = self.rank(e_vu);
        let rest = if first_rank < second_rank { e_vu } else { e_uv };
        let first_rank = first_rank.min(second_rank);
        let second_rank = self.rank(rest);

        let (before, tail) = self.split(Some(root), first_rank);
        let (_, after_first) = self.split(tail, 1);
        let middle_len = second_rank - first_rank - 1;
        let (middle, after_middle) = self.split(after_first, middle_len);
        let (_, after_second) = self.split(after_middle, 1);

        self.merge(after_second, before);
        // `middle` is already a separate treap; keeping its root parentless is
        // important after the split operations above.
        if let Some(middle) = middle {
            self.node_mut(middle).parent = None;
        }
        self.free_node(e_uv);
        self.free_node(e_vu);
    }

    pub fn is_connected(&self, u_node: NodeId, v_node: NodeId) -> bool {
        self.root_of(u_node) == self.root_of(v_node)
    }

    pub fn root_of(&self, node: NodeId) -> NodeId {
        let mut current = node;
        while let Some(parent) = self.node(current).parent {
            current = parent;
        }
        current
    }

    pub fn size_of(&self, node: NodeId) -> u32 {
        self.node(self.root_of(node)).vertex_count
    }

    pub fn fold(&self, node: NodeId) -> M {
        self.node(self.root_of(node)).fold.clone()
    }

    pub fn component_of(&self, node: NodeId) -> std::vec::Vec<Vertex> {
        let mut vertices = Vec::with_capacity(self.size_of(node) as usize);
        self.collect_vertices(self.root_of(node), &mut vertices);
        vertices
    }

    pub fn set_has_tree_edge(&mut self, v_node: NodeId, has: bool) {
        self.set_edge_flag(v_node, has, true);
    }

    pub fn set_has_nontree_edge(&mut self, v_node: NodeId, has: bool) {
        self.set_edge_flag(v_node, has, false);
    }

    pub(crate) fn set_edge_flag_without_update(
        &mut self,
        v_node: NodeId,
        has: bool,
        is_tree: bool,
    ) {
        let flag = if is_tree {
            NodeFlags::TREE_EDGE
        } else {
            NodeFlags::NONTREE_EDGE
        };
        self.node_mut(v_node).flags.set(flag, has);
    }

    pub fn find_vertex_with_tree_edge(&self, root: NodeId) -> Option<Vertex> {
        self.find_flagged_vertex(self.root_of(root), true)
    }

    pub fn find_vertex_with_nontree_edge(&self, root: NodeId) -> Option<Vertex> {
        self.find_flagged_vertex(self.root_of(root), false)
    }

    fn alloc_node(&mut self, vertex: Option<Vertex>, value: M) -> NodeId {
        let (_, id) = self.nodes.push_with(|index| {
            let index = u32::try_from(index).expect("Euler-tour node capacity exceeds NonMaxU32");
            let id =
                NodeId(NonMaxU32::new(index).expect("Euler-tour node capacity exceeds NonMaxU32"));
            (
                Node {
                    vertex,
                    fold: value.clone(),
                    value,
                    left: None,
                    right: None,
                    parent: None,
                    node_count: 1,
                    vertex_count: u32::from(vertex.is_some()),
                    flags: NodeFlags::default(),
                },
                id,
            )
        });
        self.update(id);
        id
    }

    fn free_node(&mut self, id: NodeId) {
        self.nodes
            .remove(id.get() as usize)
            .expect("invalid or freed Euler-tour node");
    }

    fn node(&self, id: NodeId) -> &Node<M> {
        self.nodes
            .get(id.get() as usize)
            .expect("invalid or freed Euler-tour node")
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node<M> {
        self.nodes
            .get_mut(id.get() as usize)
            .expect("invalid or freed Euler-tour node")
    }

    fn priority(id: NodeId) -> u32 {
        // A small deterministic integer mixer gives stable, well-distributed treap priorities.
        let mut value = id.get();
        value ^= value >> 16;
        value = value.wrapping_mul(0x7feb_352d);
        value ^= value >> 15;
        value = value.wrapping_mul(0x846c_a68b);
        value ^ (value >> 16)
    }

    fn subtree_size(&self, id: Option<NodeId>) -> u32 {
        id.map_or(0, |id| self.node(id).node_count)
    }

    fn update(&mut self, id: NodeId) {
        let (left, right, value, own_count, own_tree, own_nontree) = {
            let node = self.node(id);
            (
                node.left,
                node.right,
                node.value.clone(),
                u32::from(node.vertex.is_some()),
                node.flags.contains(NodeFlags::TREE_EDGE),
                node.flags.contains(NodeFlags::NONTREE_EDGE),
            )
        };
        let left_fold = left.map_or_else(M::identity, |left| self.node(left).fold.clone());
        let right_fold = right.map_or_else(M::identity, |right| self.node(right).fold.clone());
        let fold = left_fold.combine(&value).combine(&right_fold);
        let vertex_count = left.map_or(0, |left| self.node(left).vertex_count)
            + own_count
            + right.map_or(0, |right| self.node(right).vertex_count);
        let node_count = self.subtree_size(left) + 1 + self.subtree_size(right);
        let subtree_has_tree_edge = own_tree
            || left
                .is_some_and(|left| self.node(left).flags.contains(NodeFlags::SUBTREE_TREE_EDGE))
            || right.is_some_and(|right| {
                self.node(right)
                    .flags
                    .contains(NodeFlags::SUBTREE_TREE_EDGE)
            });
        let subtree_has_nontree_edge = own_nontree
            || left.is_some_and(|left| {
                self.node(left)
                    .flags
                    .contains(NodeFlags::SUBTREE_NONTREE_EDGE)
            })
            || right.is_some_and(|right| {
                self.node(right)
                    .flags
                    .contains(NodeFlags::SUBTREE_NONTREE_EDGE)
            });
        let node = self.node_mut(id);
        node.fold = fold;
        node.node_count = node_count;
        node.vertex_count = vertex_count;
        node.flags
            .set(NodeFlags::SUBTREE_TREE_EDGE, subtree_has_tree_edge);
        node.flags
            .set(NodeFlags::SUBTREE_NONTREE_EDGE, subtree_has_nontree_edge);
    }

    fn merge(&mut self, left: Option<NodeId>, right: Option<NodeId>) -> Option<NodeId> {
        let result = match (left, right) {
            (None, tree) | (tree, None) => tree,
            (Some(left), Some(right)) if Self::priority(left) >= Self::priority(right) => {
                let old_right = self.node_mut(left).right.take();
                if let Some(child) = old_right {
                    self.node_mut(child).parent = None;
                }
                let merged = self.merge(old_right, Some(right));
                self.node_mut(left).right = merged;
                if let Some(child) = merged {
                    self.node_mut(child).parent = Some(left);
                }
                self.update(left);
                Some(left)
            }
            (Some(left), Some(right)) => {
                let old_left = self.node_mut(right).left.take();
                if let Some(child) = old_left {
                    self.node_mut(child).parent = None;
                }
                let merged = self.merge(Some(left), old_left);
                self.node_mut(right).left = merged;
                if let Some(child) = merged {
                    self.node_mut(child).parent = Some(right);
                }
                self.update(right);
                Some(right)
            }
        };
        if let Some(root) = result {
            self.node_mut(root).parent = None;
        }
        result
    }

    /// Splits a treap into its first `count` sequence elements and the remainder.
    fn split(&mut self, root: Option<NodeId>, count: u32) -> (Option<NodeId>, Option<NodeId>) {
        let Some(root) = root else {
            debug_assert_eq!(count, 0);
            return (None, None);
        };
        self.node_mut(root).parent = None;
        let (left, right) = {
            let node = self.node_mut(root);
            (node.left.take(), node.right.take())
        };
        if let Some(child) = left {
            self.node_mut(child).parent = None;
        }
        if let Some(child) = right {
            self.node_mut(child).parent = None;
        }
        let left_size = self.subtree_size(left);
        if count <= left_size {
            let (before, new_left) = self.split(left, count);
            self.node_mut(root).left = new_left;
            if let Some(child) = new_left {
                self.node_mut(child).parent = Some(root);
            }
            self.node_mut(root).right = right;
            if let Some(child) = right {
                self.node_mut(child).parent = Some(root);
            }
            self.update(root);
            (before, Some(root))
        } else {
            let (new_right, after) = self.split(right, count - left_size - 1);
            self.node_mut(root).left = left;
            if let Some(child) = left {
                self.node_mut(child).parent = Some(root);
            }
            self.node_mut(root).right = new_right;
            if let Some(child) = new_right {
                self.node_mut(child).parent = Some(root);
            }
            self.update(root);
            (Some(root), after)
        }
    }

    fn rank(&self, node: NodeId) -> u32 {
        let mut rank = self.subtree_size(self.node(node).left);
        let mut current = node;
        while let Some(parent) = self.node(current).parent {
            if self.node(parent).right == Some(current) {
                rank += self.subtree_size(self.node(parent).left) + 1;
            }
            current = parent;
        }
        rank
    }

    fn reroot(&mut self, node: NodeId) -> Option<NodeId> {
        let root = self.root_of(node);
        let rank = self.rank(node);
        let (before, rest) = self.split(Some(root), rank);
        let (middle, after) = self.split(rest, 1);
        debug_assert_eq!(middle, Some(node));
        let suffix = self.merge(middle, after);
        self.merge(suffix, before)
    }

    fn set_edge_flag(&mut self, node: NodeId, has: bool, is_tree: bool) {
        let flag = if is_tree {
            NodeFlags::TREE_EDGE
        } else {
            NodeFlags::NONTREE_EDGE
        };
        self.node_mut(node).flags.set(flag, has);
        let mut current = Some(node);
        while let Some(id) = current {
            self.update(id);
            current = self.node(id).parent;
        }
    }

    fn find_flagged_vertex(&self, root: NodeId, is_tree: bool) -> Option<Vertex> {
        let (own_flag, subtree_flag) = if is_tree {
            (NodeFlags::TREE_EDGE, NodeFlags::SUBTREE_TREE_EDGE)
        } else {
            (NodeFlags::NONTREE_EDGE, NodeFlags::SUBTREE_NONTREE_EDGE)
        };
        let has_subtree_flag = |node: &Node<M>| node.flags.contains(subtree_flag);
        let mut current = root;
        loop {
            let node = self.node(current);
            if let Some(left) = node.left.filter(|left| has_subtree_flag(self.node(*left))) {
                current = left;
                continue;
            }
            if node.flags.contains(own_flag) {
                return node.vertex;
            }
            current = node
                .right
                .filter(|right| has_subtree_flag(self.node(*right)))?;
        }
    }

    fn collect_vertices(&self, id: NodeId, output: &mut Vec<Vertex>) {
        let node = self.node(id);
        if let Some(left) = node.left {
            self.collect_vertices(left, output);
        }
        if let Some(vertex) = node.vertex {
            output.push(vertex);
        }
        if let Some(right) = node.right {
            self.collect_vertices(right, output);
        }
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

    fn vertex(index: u32) -> Vertex {
        Vertex::new(index).unwrap()
    }

    fn make_vertices(tree: &mut EulerTourTree<Sum>, count: u32) -> Vec<NodeId> {
        (0..count)
            .map(|index| tree.alloc_vertex(vertex(index), Sum(index as u64 + 1)))
            .collect()
    }

    fn sorted_component(tree: &EulerTourTree<Sum>, node: NodeId) -> Vec<u32> {
        let mut vertices: Vec<_> = tree
            .component_of(node)
            .into_iter()
            .map(Vertex::get)
            .collect();
        vertices.sort_unstable();
        vertices
    }

    #[test]
    fn link_connects_components_and_tracks_size_fold_and_members() {
        let mut tree = EulerTourTree::<Sum>::new();
        let nodes = make_vertices(&mut tree, 4);
        let (edge_01, back_10) = tree.link(nodes[0], nodes[1]);
        assert!(tree.is_connected(nodes[0], nodes[1]));
        assert_eq!(tree.size_of(nodes[0]), 2);
        assert_eq!(tree.fold(nodes[1]), Sum(3));
        assert_eq!(sorted_component(&tree, nodes[0]), vec![0, 1]);
        assert_eq!(tree.root_of(edge_01), tree.root_of(back_10));

        tree.link(nodes[2], nodes[3]);
        assert!(!tree.is_connected(nodes[0], nodes[2]));
        tree.link(nodes[1], nodes[2]);
        assert!(tree.is_connected(nodes[0], nodes[3]));
        assert_eq!(tree.size_of(nodes[2]), 4);
        assert_eq!(tree.fold(nodes[3]), Sum(10));
        assert_eq!(sorted_component(&tree, nodes[2]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn fold_preserves_in_order_monoid_combination() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Text(String);
        impl Monoid for Text {
            fn identity() -> Self {
                Self(String::new())
            }
            fn combine(&self, other: &Self) -> Self {
                Self(format!("{}{}", self.0, other.0))
            }
        }

        let mut tree = EulerTourTree::<Text>::new();
        let a = tree.alloc_vertex(vertex(0), Text("a".into()));
        let b = tree.alloc_vertex(vertex(1), Text("b".into()));
        tree.link(a, b);
        assert_eq!(tree.fold(a), Text("ab".into()));
    }

    #[test]
    fn cut_splits_tree_and_preserves_each_resulting_tour() {
        let mut tree = EulerTourTree::<Sum>::new();
        let nodes = make_vertices(&mut tree, 5);
        let edge_01 = tree.link(nodes[0], nodes[1]);
        let edge_12 = tree.link(nodes[1], nodes[2]);
        let edge_13 = tree.link(nodes[1], nodes[3]);
        assert_eq!(tree.size_of(nodes[0]), 4);
        tree.link(nodes[3], nodes[4]);

        tree.cut(edge_12.0, edge_12.1);
        assert!(!tree.is_connected(nodes[0], nodes[2]));
        assert!(tree.is_connected(nodes[0], nodes[4]));
        assert_eq!(tree.size_of(nodes[2]), 1);
        assert_eq!(tree.size_of(nodes[3]), 4);
        assert_eq!(tree.fold(nodes[2]), Sum(3));
        assert_eq!(sorted_component(&tree, nodes[0]), vec![0, 1, 3, 4]);
        assert_eq!(sorted_component(&tree, nodes[2]), vec![2]);

        tree.cut(edge_01.0, edge_01.1);
        assert!(!tree.is_connected(nodes[0], nodes[1]));
        assert_eq!(tree.size_of(nodes[0]), 1);
        assert_eq!(tree.size_of(nodes[1]), 3);
        assert_eq!(sorted_component(&tree, nodes[3]), vec![1, 3, 4]);
        tree.cut(edge_13.0, edge_13.1);
        assert_eq!(tree.size_of(nodes[3]), 2);
        assert_eq!(tree.size_of(nodes[1]), 1);
        assert_eq!(sorted_component(&tree, nodes[3]), vec![3, 4]);
    }

    #[test]
    fn finds_and_clears_tree_and_nontree_edge_flags() {
        let mut tree = EulerTourTree::<Sum>::new();
        let nodes = make_vertices(&mut tree, 3);
        tree.link(nodes[0], nodes[1]);
        tree.link(nodes[1], nodes[2]);

        assert_eq!(tree.find_vertex_with_tree_edge(nodes[0]), None);
        assert_eq!(tree.find_vertex_with_nontree_edge(nodes[0]), None);
        tree.set_has_tree_edge(nodes[2], true);
        tree.set_has_nontree_edge(nodes[1], true);
        assert_eq!(tree.find_vertex_with_tree_edge(nodes[0]), Some(vertex(2)));
        assert_eq!(
            tree.find_vertex_with_nontree_edge(nodes[2]),
            Some(vertex(1))
        );

        tree.set_has_tree_edge(nodes[2], false);
        tree.set_has_nontree_edge(nodes[1], false);
        assert_eq!(tree.find_vertex_with_tree_edge(nodes[0]), None);
        assert_eq!(tree.find_vertex_with_nontree_edge(nodes[0]), None);
    }

    #[test]
    fn isolated_vertex_can_be_freed_and_reused() {
        let mut tree = EulerTourTree::<Sum>::new();
        let node = tree.alloc_vertex(vertex(8), Sum(9));
        tree.free_vertex(node);
        let reused = tree.alloc_vertex(vertex(9), Sum(10));
        assert_eq!(node, reused);
        assert_eq!(tree.component_of(reused), vec![vertex(9)]);
        assert_eq!(tree.fold(reused), Sum(10));
    }
}
