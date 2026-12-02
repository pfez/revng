;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt %s -weave-postdominators -S -o - | FileCheck %s

; function tags metadata needed for all the tests
declare !revng.tags !0 void @scope_closer(ptr)
declare !revng.tags !1 void @goto_block()
!0 = !{!"marker", !"scope-closer"}
!1 = !{!"marker", !"goto-block"}

; the inverse of the example of the design: `left` dominates `b` and `c`, but
; not `d`, so a common successor of `b` and `c` is injected before `exit`

define void @design_example(i1 %c1, i1 %c2) {
entry:
  br i1 %c1, label %left, label %d

left:
  br i1 %c2, label %b, label %c

b:
  br label %exit

c:
  br label %exit

d:
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define void @design_example
; CHECK: b:
; CHECK-NEXT: br label %exit_weave
; CHECK: c:
; CHECK-NEXT: br label %exit_weave
; CHECK: d:
; CHECK-NEXT: br label %exit
; CHECK: exit:
; CHECK-NEXT: ret void
; CHECK: exit_weave:
; CHECK-NEXT: br label %exit

; all the predecessors of `exit` are reached directly from its immediate
; dominator, so there's nothing to weave

define void @nothing_to_weave(i32 %x) {
entry:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  br label %exit

c:
  br label %exit

d:
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define void @nothing_to_weave
; CHECK-NOT: _weave

; nested sets: `left2` dominates `b` and `c`, and `left1` dominates `b`, `c` and
; `d`. The second set is woven after the first, through the node injected by
; the first.

define void @nested_sets(i1 %c1, i1 %c2, i1 %c3) {
entry:
  br i1 %c1, label %left1, label %e

left1:
  br i1 %c2, label %left2, label %d

left2:
  br i1 %c3, label %b, label %c

b:
  br label %exit

c:
  br label %exit

d:
  br label %exit

e:
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define void @nested_sets
; CHECK: b:
; CHECK-NEXT: br label %exit_weave
; CHECK: c:
; CHECK-NEXT: br label %exit_weave
; CHECK: d:
; CHECK-NEXT: br label %exit_weave1
; CHECK: e:
; CHECK-NEXT: br label %exit
; CHECK: exit_weave:
; CHECK-NEXT: br label %exit_weave1
; CHECK: exit_weave1:
; CHECK-NEXT: br label %exit

; two candidates, one after the other: `m`, the immediate dominator of `exit`,
; ends the region of `exit`, and is the second candidate

define void @consecutive_candidates(i1 %cond1, i1 %cond2, i1 %cond3, i1 %cond4) {
entry:
  br i1 %cond1, label %left, label %d

left:
  br i1 %cond2, label %b, label %c

b:
  br label %m

c:
  br label %m

d:
  br label %m

m:
  br i1 %cond3, label %left2, label %d2

left2:
  br i1 %cond4, label %b2, label %c2

b2:
  br label %exit

c2:
  br label %exit

d2:
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define void @consecutive_candidates
; CHECK: b:
; CHECK-NEXT: br label %m_weave
; CHECK: c:
; CHECK-NEXT: br label %m_weave
; CHECK: d:
; CHECK-NEXT: br label %m
; CHECK: b2:
; CHECK-NEXT: br label %exit_weave
; CHECK: c2:
; CHECK-NEXT: br label %exit_weave
; CHECK: d2:
; CHECK-NEXT: br label %exit
; CHECK-DAG: m_weave:
; CHECK-DAG: exit_weave:

; `b` reaches `exit` through a `scope_closer` edge, `c` through a CFG edge:
; the `scope_closer` edge is redirected to the injected node, which is
; reachable on the CFG through `c`

define void @scope_closer_predecessor(i1 %c1, i1 %c2) {
entry:
  br i1 %c1, label %left, label %d

left:
  br i1 %c2, label %b, label %c

b:
  call void @scope_closer(ptr blockaddress(@scope_closer_predecessor, %exit))
  unreachable

c:
  br label %exit

d:
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define void @scope_closer_predecessor
; CHECK: b:
; CHECK-NEXT: call void @scope_closer(ptr blockaddress(@scope_closer_predecessor, %exit_weave))
; CHECK-NEXT: unreachable
; CHECK: c:
; CHECK-NEXT: br label %exit_weave
; CHECK: d:
; CHECK-NEXT: br label %exit
; CHECK: exit_weave:
; CHECK-NEXT: br label %exit

; both `b` and `c` reach `exit` through `scope_closer` edges: a node injected
; between them and `exit` would be unreachable on the CFG, so nothing is done

define void @scope_closer_predecessors_only(i1 %c1, i1 %c2) {
entry:
  br i1 %c1, label %left, label %d

left:
  br i1 %c2, label %b, label %c

b:
  call void @scope_closer(ptr blockaddress(@scope_closer_predecessors_only, %exit))
  unreachable

c:
  call void @scope_closer(ptr blockaddress(@scope_closer_predecessors_only, %exit))
  unreachable

d:
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define void @scope_closer_predecessors_only
; CHECK-NOT: _weave
