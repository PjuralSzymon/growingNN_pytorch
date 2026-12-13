"""Width groups: the tensor and parameter axes that must keep the same size.

Built from the operation roles of :mod:`op_roles`. An operation that carries an axis joins its
input and output axis; one that absorbs it joins the input axis with the parameter axes that read
it; one that produces it joins its parameter axes with the output axis. Changing the width of a
layer means changing the size of every axis in one group, whatever the layers are called or how
they are written.

A group is

- **pinned** when it reaches the model's input or output (input channels, the number of classes,
  the vocabulary, a sequence or image axis): its size is not ours to change;
- **blocked** when an operation does not accept a different size (a reshape to a fixed head shape,
  a flatten of a spatial map), when an operation gives one of its axes a size that follows none of
  its inputs or parameters (the channels of a grouped convolution, which grow only in whole
  groups), or when its axes disagree on the size;
- **resizable** when it is neither and some parameter axis produces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.fx as fx

from growingnn.utils.fx.op_roles import (
    AxisEffect, ConstantSlot, GraphRoles, ParamAxis, Production, TensorAxis, analyse_graph_roles,
)

Member = TensorAxis | ParamAxis | ConstantSlot


@dataclass
class WidthGroup:
    size: int
    tensors: list[TensorAxis] = field(default_factory=list)
    producers: list[Production] = field(default_factory=list)
    absorbers: set[ParamAxis] = field(default_factory=set)      # read the width
    features: dict[ParamAxis, float] = field(default_factory=dict)  # one value per feature
    constants: set[ConstantSlot] = field(default_factory=set)
    pinned: bool = False
    blocked: bool = False

    @property
    def producer_params(self) -> set[ParamAxis]:
        return {param for production in self.producers for param in production.params}

    @property
    def producer_nodes(self) -> list[str]:
        return list(dict.fromkeys(production.output.node for production in self.producers))

    @property
    def size_can_change(self) -> bool:
        """The graph accepts another size here: it reaches neither the model's input nor output
        (not pinned), and no operation fixes it (not blocked)."""
        return not self.pinned and not self.blocked

    @property
    def resizable(self) -> bool:
        """The size can change, parameters produce it, and no parameter axis must be both random
        (producer) and zero (absorber), as with tied input and output embeddings."""
        return (self.size_can_change and bool(self.producers)
                and not (self.producer_params & self.absorbers))

    def params(self) -> set[ParamAxis]:
        return self.producer_params | self.absorbers | set(self.features)


class WidthGroups:
    """Width groups of one graph, for one example input."""

    def __init__(self, roles: GraphRoles):
        self.roles = roles
        self._parent: dict[Member, Member] = {}
        self._build()

    @classmethod
    def analyse(cls, gm: fx.GraphModule, *example_inputs: torch.Tensor) -> WidthGroups:
        return cls(analyse_graph_roles(gm, *example_inputs))

    # ----- union-find -------------------------------------------------------------------------

    def _find(self, member: Member) -> Member:
        self._parent.setdefault(member, member)
        root = member
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[member] != root:
            self._parent[member], member = root, self._parent[member]
        return root

    def _join(self, *members: Member) -> None:
        roots = [self._find(member) for member in members]
        for root in roots[1:]:
            self._parent[root] = roots[0]

    # ----- building ---------------------------------------------------------------------------

    def _build(self) -> None:
        blocked: list[Member] = []
        absorbers: list[tuple[ParamAxis, Member]] = []
        features: list[tuple[ParamAxis, float]] = []
        constants: list[ConstantSlot] = []
        productions: list[Production] = []
        # Output axes whose size follows an input axis (carried) or parameter axes (produced).
        follows: set[TensorAxis] = set()
        for op in self.roles.ops.values():
            for role in op.axes:
                self._join(role.input, *role.partners, *role.params, *role.constants)
                constants.extend(role.constants)
                if role.effect is AxisEffect.CARRIES:
                    self._join(role.input, role.output, *role.more_outputs)
                    follows.update((role.output, *role.more_outputs))
                    neutral = dict(role.neutral)
                    features.extend((param, neutral.get(param, 0.0)) for param in role.params)
                elif role.effect is AxisEffect.ABSORBS:
                    absorbers.extend((param, role.input) for param in role.params)
                else:
                    blocked.append(role.input)
            for production in op.productions:
                self._join(production.output, *production.params, *production.constants)
                constants.extend(production.constants)
                productions.append(production)
                follows.add(production.output)

        self.groups: dict[Member, WidthGroup] = {}
        for member in list(self._parent):
            root = self._find(member)
            if root not in self.groups:
                self.groups[root] = WidthGroup(size=-1)
            group = self.groups[root]
            if isinstance(member, TensorAxis):
                group.tensors.append(member)
                size = self.roles.shapes[member.node][member.output][member.axis]
                if group.size not in (-1, size):
                    group.blocked = True
                group.size = size if group.size == -1 else group.size
        for production in productions:
            self.group_of(production.output).producers.append(production)
        for param, member in absorbers:
            self.group_of(member).absorbers.add(param)
        for param, value in features:
            self.group_of(param).features.setdefault(param, value)
        for slot in constants:
            self.group_of(slot).constants.add(slot)
        for member in blocked:
            self.group_of(member).blocked = True
        for group in self.groups.values():
            # An operation's output axis that follows nothing keeps its size whatever the rest of
            # the group does, so the group cannot change size.
            if any(t.node in self.roles.ops and t not in follows for t in group.tensors):
                group.blocked = True
        boundary = {axis for axis in self.roles.outputs}
        for root, group in self.groups.items():
            if any(t.node in self.roles.inputs or t in boundary for t in group.tensors):
                group.pinned = True

    # ----- queries ----------------------------------------------------------------------------

    def group_of(self, member: Member) -> WidthGroup:
        return self.groups[self._find(member)]

    def all(self) -> list[WidthGroup]:
        return list(self.groups.values())

    def produced_by(self, node_name: str) -> list[WidthGroup]:
        """Groups whose width the operation *node_name* creates."""
        op = self.roles.ops.get(node_name)
        if op is None:
            return []
        return list({id(g): g for g in (self.group_of(p.output) for p in op.productions)}.values())

    def output_group(self, node_name: str) -> WidthGroup | None:
        """The single group that operation *node_name* produces, if there is exactly one."""
        groups = self.produced_by(node_name)
        return groups[0] if len(groups) == 1 else None
