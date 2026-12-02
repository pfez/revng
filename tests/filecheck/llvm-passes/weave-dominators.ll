;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt %s -weave-dominators -S -o - | FileCheck %s

; function tags metadata needed for all the tests
declare !revng.tags !0 void @scope_closer(ptr)
declare !revng.tags !1 void @goto_block()
!0 = !{!"marker", !"scope-closer"}
!1 = !{!"marker", !"goto-block"}

; the example of the design: `e` post-dominates `b` and `c`, but not `d`, so a
; common predecessor of `b` and `c` is injected after `a`

define void @design_example(i32 %x) {
a:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  br label %e

c:
  br label %e

d:
  br label %f

e:
  br label %f

f:
  ret void
}

; CHECK-LABEL: define void @design_example
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %d [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: ]
; CHECK: b:
; CHECK-NEXT: br label %e
; CHECK: c:
; CHECK-NEXT: br label %e
; CHECK: d:
; CHECK-NEXT: br label %f
; CHECK: e:
; CHECK-NEXT: br label %f
; CHECK: f:
; CHECK-NEXT: ret void
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %b
; CHECK-NEXT: i32 1, label %c
; CHECK-NEXT: ]

; the default of `a` goes to `b`, which is woven with `c`: the default moves to
; the injected node, and stays its default

define void @default_woven(i32 %x) {
a:
  switch i32 %x, label %b [
    i32 0, label %c
    i32 1, label %d
  ]

b:
  br label %e

c:
  br label %e

d:
  br label %f

e:
  br label %f

f:
  ret void
}

; CHECK-LABEL: define void @default_woven
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %a_weave [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %d
; CHECK-NEXT: ]
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %c
; CHECK-NEXT: ]

; the cases going to the woven successors keep their relative order, `c` first
; and then `b`, and the default of the injected node, which is never taken, is
; the destination of the first one, so that `c` comes before `b` among the
; successors of the injected node too

define void @case_order(i32 %x) {
a:
  switch i32 %x, label %d [
    i32 0, label %c
    i32 1, label %b
    i32 2, label %c
    i32 3, label %e
  ]

b:
  br label %g

c:
  br label %g

d:
  br label %h

e:
  br label %h

g:
  br label %h

h:
  ret void
}

; CHECK-LABEL: define void @case_order
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %d [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: i32 2, label %a_weave
; CHECK-NEXT: i32 3, label %e
; CHECK-NEXT: ]
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %c [
; CHECK-NEXT: i32 0, label %c
; CHECK-NEXT: i32 1, label %b
; CHECK-NEXT: i32 2, label %c
; CHECK-NEXT: ]

; all the successors of `a` reach its immediate post-dominator directly, so
; there's nothing to weave

define void @nothing_to_weave(i32 %x) {
a:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  br label %e

c:
  br label %e

d:
  br label %e

e:
  ret void
}

; CHECK-LABEL: define void @nothing_to_weave
; CHECK-NOT: _weave

; nested sets: `f` post-dominates `b` and `c`, and `g` post-dominates `b`, `c`
; and `d`. The second set is woven after the first, through the node injected
; by the first.

define void @nested_sets(i32 %x) {
a:
  switch i32 %x, label %e [
    i32 0, label %b
    i32 1, label %c
    i32 2, label %d
  ]

b:
  br label %f

c:
  br label %f

d:
  br label %g

e:
  br label %h

f:
  br label %g

g:
  br label %h

h:
  ret void
}

; CHECK-LABEL: define void @nested_sets
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %e [
; CHECK-NEXT: i32 0, label %a_weave1
; CHECK-NEXT: i32 1, label %a_weave1
; CHECK-NEXT: i32 2, label %a_weave1
; CHECK-NEXT: ]
; CHECK: d:
; CHECK-NEXT: br label %g
; CHECK: e:
; CHECK-NEXT: br label %h
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %b
; CHECK-NEXT: i32 1, label %c
; CHECK-NEXT: ]
; CHECK: a_weave1:
; CHECK-NEXT: switch i32 %x, label %a_weave [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: i32 2, label %d
; CHECK-NEXT: ]

; both `e` and `g` post-dominate `b` and `c`: they are woven only once

define void @same_set_twice(i32 %x) {
a:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  br label %e

c:
  br label %e

d:
  br label %f

e:
  br label %g

g:
  br label %f

f:
  ret void
}

; CHECK-LABEL: define void @same_set_twice
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %d [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: ]
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %b
; CHECK-NEXT: i32 1, label %c
; CHECK-NEXT: ]
; CHECK-NOT: a_weave1

; two candidates, one after the other: `m`, the immediate post-dominator of
; `a`, ends the region of `a`, and starts the one of the second candidate

define void @consecutive_candidates(i32 %x, i32 %y) {
a:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  br label %e

c:
  br label %e

d:
  br label %m

e:
  br label %m

m:
  switch i32 %y, label %p [
    i32 0, label %n
    i32 1, label %o
  ]

n:
  br label %q

o:
  br label %q

p:
  br label %r

q:
  br label %r

r:
  ret void
}

; CHECK-LABEL: define void @consecutive_candidates
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %d [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: ]
; CHECK: m:
; CHECK-NEXT: switch i32 %y, label %p [
; CHECK-NEXT: i32 0, label %m_weave
; CHECK-NEXT: i32 1, label %m_weave
; CHECK-NEXT: ]
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %b
; CHECK-NEXT: i32 1, label %c
; CHECK-NEXT: ]
; CHECK: m_weave:
; CHECK-NEXT: switch i32 %y, label %n [
; CHECK-NEXT: i32 0, label %n
; CHECK-NEXT: i32 1, label %o
; CHECK-NEXT: ]

; a candidate in the region of another one: `b` is a successor of `a`, and its
; region is part of the region of `a`. Both are woven.

define void @nested_candidates(i32 %x, i32 %y) {
a:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  switch i32 %y, label %b3 [
    i32 0, label %b1
    i32 1, label %b2
  ]

b1:
  br label %b4

b2:
  br label %b4

b3:
  br label %b5

b4:
  br label %b5

b5:
  br label %e

c:
  br label %e

d:
  br label %f

e:
  br label %f

f:
  ret void
}

; CHECK-LABEL: define void @nested_candidates
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %d [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: ]
; CHECK: b:
; CHECK-NEXT: switch i32 %y, label %b3 [
; CHECK-NEXT: i32 0, label %b_weave
; CHECK-NEXT: i32 1, label %b_weave
; CHECK-NEXT: ]
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %b
; CHECK-NEXT: i32 1, label %c
; CHECK-NEXT: ]
; CHECK: b_weave:
; CHECK-NEXT: switch i32 %y, label %b1 [
; CHECK-NEXT: i32 0, label %b1
; CHECK-NEXT: i32 1, label %b2
; CHECK-NEXT: ]

; the immediate post-dominator of `a` is the virtual root of the post-dominator
; tree, since there are two exits: its region contains all the nodes it reaches

define void @multiple_exits(i32 %x) {
a:
  switch i32 %x, label %d [
    i32 0, label %b
    i32 1, label %c
  ]

b:
  br label %e

c:
  br label %e

d:
  ret void

e:
  ret void
}

; CHECK-LABEL: define void @multiple_exits
; CHECK: a:
; CHECK-NEXT: switch i32 %x, label %d [
; CHECK-NEXT: i32 0, label %a_weave
; CHECK-NEXT: i32 1, label %a_weave
; CHECK-NEXT: ]
; CHECK: a_weave:
; CHECK-NEXT: switch i32 %x, label %b [
; CHECK-NEXT: i32 0, label %b
; CHECK-NEXT: i32 1, label %c
; CHECK-NEXT: ]
