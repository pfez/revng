//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Pass.h"

#include "revng/ADT/LazySmallBitVector.h"
#include "revng/RestructureCFG/ScopeGraphGraphTraits.h"
#include "revng/RestructureCFG/ScopeGraphUtils.h"
#include "revng/Support/Assert.h"
#include "revng/Support/Debug.h"
#include "revng/Support/GraphAlgorithms.h"
#include "revng/Support/IRBuilder.h"

using namespace llvm;

static Logger Log("weaving");

// Dominator weaving and post-dominator weaving are the same algorithm, run on
// the `ScopeGraph` and on its inverse, respectively. In the following, the
// woven graph is the `ScopeGraph` for dominator weaving, and its inverse for
// post-dominator weaving. Unless stated otherwise, successors, reachability and
// post-dominance refer to the woven graph: for post-dominator weaving, they are
// predecessors, inverse reachability and dominance on the `ScopeGraph`.

using ScopeView = Scope<BasicBlock *>;
using InverseScopeView = Inverse<Scope<BasicBlock *>>;

template<bool Dominator>
using WovenGraph = std::conditional_t<Dominator, ScopeView, InverseScopeView>;

using DomTree = DomTreeOnView<BasicBlock, Scope>;
using PostDomTree = PostDomTreeOnView<BasicBlock, Scope>;

/// The post-dominator tree of the woven graph
template<bool Dominator>
using WovenPostDomTree = std::conditional_t<Dominator, PostDomTree, DomTree>;

/// \return the nodes of \p F in reverse post-order of the woven graph, starting
///         from the entry of the `ScopeGraph` for dominator weaving, and from
///         its single exit for post-dominator weaving
template<bool Dominator>
static SmallVector<BasicBlock *> getTopologicalOrder(Function &F) {
  SmallVector<BasicBlock *> Result;
  if constexpr (Dominator) {
    llvm::copy(ReversePostOrderTraversal(Scope(&F)),
               std::back_inserter(Result));
  } else {
    // `Inverse` holds a reference to the graph it wraps
    ScopeView Exit(getSingleScopeGraphExit(F));
    InverseScopeView InverseGraph(Exit);
    llvm::copy(ReversePostOrderTraversal(InverseGraph),
               std::back_inserter(Result));
  }
  return Result;
}

/// \return true if \p BB, with \p SuccessorsCount distinct successors, is a
///         weaving candidate: a node with at least 3 successors, which for
///         dominator weaving must be a `switch`
template<bool Dominator>
static bool isWeavingCandidate(BasicBlock *BB, size_t SuccessorsCount) {
  if (SuccessorsCount < 3)
    return false;

  if constexpr (Dominator)
    return isa<SwitchInst>(BB->getTerminator());
  else
    return true;
}

/// A weaving candidate, along with the sets of its successors to weave
struct WeavingCandidate {
  BasicBlock *Node = nullptr;

  /// The successors of `Node`, without duplicates
  SmallSetVector<BasicBlock *, 4> Successors;

  /// The sets of successors to weave, in the order in which they have to be
  /// woven. Each one is a subset of `Successors`, with a bit for each of them.
  SmallVector<SmallBitVector, 2> ToWeave;
};

/// Collects the weaving candidates of \p F, along with the sets of their
/// successors to weave, in a single visit of the woven graph.
///
/// The region of a candidate is made of the nodes between the candidate and its
/// immediate post-dominator, both excluded. Each node in the region
/// post-dominating at least 2 successors of the candidate, but not all of them,
/// determines a set of successors to weave.
///
/// A node is in the region of a candidate if it's reachable from the candidate,
/// but not from its immediate post-dominator. To find this out for all the
/// candidates at once, each node has a bitset, with a bit for each candidate:
/// the candidates whose region contains it. A node gets the bitsets of its
/// predecessors, removes the candidates whose region it ends, being their
/// immediate post-dominator, and adds itself if it's a candidate, before
/// propagating its bitset to its successors. The woven graph must be acyclic,
/// so that the bitset of a node is complete when the nodes are visited in
/// topological order.
///
/// This works because, if a node is in the region of a candidate, each of its
/// successors either is the immediate post-dominator of the candidate, or is in
/// the region of the candidate too. Indeed, the immediate post-dominator of the
/// candidate post-dominates the node. If a successor were reachable from the
/// immediate post-dominator, and different from it, the successor would reach
/// the immediate post-dominator too, making a cycle. So, the bit of a candidate
/// goes only through its region, up to its immediate post-dominator, which
/// removes it.
template<bool Dominator>
static SmallVector<WeavingCandidate> collectWeavingCandidates(Function &F) {
  using Graph = WovenGraph<Dominator>;

  // The `ScopeGraph` doesn't change while collecting the candidates, so
  // post-dominance can be computed once, at the beginning
  WovenPostDomTree<Dominator> PostDominators;
  PostDominators.recalculate(F);

  SmallVector<BasicBlock *> Order = getTopologicalOrder<Dominator>(F);
  DenseMap<BasicBlock *, unsigned> OrderIndex;
  for (auto &&[Index, BB] : llvm::enumerate(Order)) {
    // The visit of post-dominator weaving starts from the exit, so it can reach
    // nodes which are not reachable from the entry of the `ScopeGraph`, and
    // which are not in its dominator tree. Like the other passes on the
    // `ScopeGraph`, we don't expect any.
    revng_assert(PostDominators.getNode(BB) != nullptr,
                 "All the nodes must be reachable from the entry");
    OrderIndex[BB] = Index;
  }

  auto GetSuccessors = [](BasicBlock *BB) {
    SmallSetVector<BasicBlock *, 4> Result;
    for (BasicBlock *Successor : children<Graph>(BB))
      Result.insert(Successor);
    return Result;
  };

  // Find the candidates, and the nodes ending their regions: their immediate
  // post-dominators. A candidate whose immediate post-dominator is the virtual
  // root of the post-dominator tree has a region ending only at the exits.
  SmallVector<WeavingCandidate> Candidates;
  DenseMap<BasicBlock *, unsigned> CandidateIndex;
  DenseMap<BasicBlock *, SmallVector<unsigned, 1>> EndedRegions;
  for (BasicBlock *BB : Order) {
    SmallSetVector<BasicBlock *, 4> Successors = GetSuccessors(BB);
    if (not isWeavingCandidate<Dominator>(BB, Successors.size()))
      continue;

    unsigned Index = Candidates.size();
    CandidateIndex[BB] = Index;

    auto *TreeNode = PostDominators.getNode(BB);
    if (auto *IPDom = TreeNode->getIDom(); IPDom and IPDom->getBlock())
      EndedRegions[IPDom->getBlock()].push_back(Index);

    revng_log(Log,
              "Candidate " << BB->getName() << " with " << Successors.size()
                           << " successors");
    Candidates.push_back({ BB, std::move(Successors), {} });
  }

  if (Candidates.empty())
    return Candidates;

  SmallVector<LazySmallBitVector> Regions(Order.size());
  for (auto &&[Index, BB] : llvm::enumerate(Order)) {
    // The bitset of `BB` is complete, and no longer needed after this
    // iteration
    LazySmallBitVector InRegion = std::move(Regions[Index]);

    // `BB` is not in the regions it ends
    for (unsigned Ended : EndedRegions.lookup(BB))
      InRegion.unset(Ended);

    for (unsigned RegionIndex : InRegion) {
      WeavingCandidate &Candidate = Candidates[RegionIndex];

      SmallBitVector PostDominated(Candidate.Successors.size());
      for (auto &&[SuccessorIndex, Successor] :
           llvm::enumerate(Candidate.Successors))
        if (PostDominators.dominates(BB, Successor))
          PostDominated.set(SuccessorIndex);

      unsigned PostDominatedCount = PostDominated.count();
      if (PostDominatedCount >= 2
          and PostDominatedCount < Candidate.Successors.size()) {
        revng_log(Log,
                  BB->getName()
                    << " post-dominates " << PostDominatedCount
                    << " successors of " << Candidate.Node->getName());
        Candidate.ToWeave.push_back(std::move(PostDominated));
      }
    }

    // A candidate is not in its own region, but its successors are
    if (auto It = CandidateIndex.find(BB); It != CandidateIndex.end())
      InRegion.set(It->second);

    for (BasicBlock *Successor : GetSuccessors(BB)) {
      // A reverse post-order visit reaches all the successors of the nodes it
      // reaches
      auto It = OrderIndex.find(Successor);
      revng_assert(It != OrderIndex.end());
      unsigned SuccessorIndex = It->second;
      revng_assert(SuccessorIndex > Index,
                   "Weaving requires an acyclic ScopeGraph");
      Regions[SuccessorIndex] |= InRegion;
    }
  }

  llvm::erase_if(Candidates, [](const WeavingCandidate &Candidate) {
    return Candidate.ToWeave.empty();
  });

  return Candidates;
}

/// Injects a new node between \p Node, a `switch`, and \p Targets, a strict
/// subset of its successors with at least 2 elements, so that \p Node reaches
/// all of them through the new node.
///
/// The new node is a `switch` on the same condition, with the cases of \p Node
/// going to \p Targets, in the same order. Its default is the one of \p Node,
/// if it goes to \p Targets. Otherwise, it's never taken, and it's the
/// destination of the first case. Either way, since the successors of a
/// `switch` start from the default, followed by the cases, the successors of
/// the new node are in the same relative order as they are in \p Node.
///
/// In \p Node, the cases going to \p Targets, and the default if it does, go to
/// the new node instead.
///
/// \return the new node
static BasicBlock *
weaveSuccessors(BasicBlock *Node,
                const SmallSetVector<BasicBlock *, 4> &Targets) {
  revng_log(Log,
            "Weaving " << Targets.size() << " successors of "
                       << Node->getName());

  // A block with a `scope_closer` edge has no other `ScopeGraph` successors, so
  // all the successors of a `switch` are reached through its terminator
  auto *Switch = cast<SwitchInst>(Node->getTerminator());
  revng_assert(not isScopeCloserBlock(Node));

  // The predecessor of the targets changes from `Node` to the new node
  for (BasicBlock *Target : Targets)
    revng_assert(Target->phis().empty());

  SmallVector<std::pair<ConstantInt *, BasicBlock *>> WovenCases;
  for (auto Case : Switch->cases())
    if (Targets.contains(Case.getCaseSuccessor()))
      WovenCases.push_back({ Case.getCaseValue(), Case.getCaseSuccessor() });

  // At most one of the targets is reached only through the default
  revng_assert(not WovenCases.empty());

  BasicBlock *Default = Switch->getDefaultDest();
  bool IsDefaultWoven = Targets.contains(Default);
  BasicBlock *WeaveDefault = IsDefaultWoven ? Default :
                                              WovenCases.front().second;

  BasicBlock *Weave = BasicBlock::Create(Node->getContext(),
                                         Node->getName() + "_weave",
                                         Node->getParent());
  revng::IRBuilder Builder(Weave, Switch->getDebugLoc());
  SwitchInst *WeaveSwitch = Builder.CreateSwitch(Switch->getCondition(),
                                                 WeaveDefault,
                                                 WovenCases.size());
  for (const auto &[Value, Destination] : WovenCases)
    WeaveSwitch->addCase(Value, Destination);

  for (auto Case : Switch->cases())
    if (Targets.contains(Case.getCaseSuccessor()))
      Case.setSuccessor(Weave);

  if (IsDefaultWoven)
    Switch->setDefaultDest(Weave);

  return Weave;
}

/// \return true if \p Source reaches \p Target through a `ScopeGraph` edge
///         which is also a CFG edge
static bool hasCFGScopeGraphEdge(BasicBlock *Source, BasicBlock *Target) {
  return not isGotoBlock(Source) and is_contained(successors(Source), Target);
}

/// Injects a new node between \p Sources, a strict subset of the `ScopeGraph`
/// predecessors of \p Node with at least 2 elements, and \p Node, so that all
/// of them reach \p Node through the new node, which does nothing else.
///
/// If all the \p Sources reach \p Node through `scope_closer` edges, the new
/// node would be unreachable on the CFG, so nothing is done.
///
/// \return the new node, or nullptr if nothing was done
static BasicBlock *
weavePredecessors(const ScopeGraphBuilder &SGBuilder,
                  BasicBlock *Node,
                  const SmallSetVector<BasicBlock *, 4> &Sources) {
  auto CFGSource = llvm::find_if(Sources, [Node](BasicBlock *Source) {
    return hasCFGScopeGraphEdge(Source, Node);
  });
  if (CFGSource == Sources.end()) {
    revng_log(Log,
              "Not weaving " << Sources.size() << " predecessors of "
                             << Node->getName()
                             << ": they are all scope_closer edges");
    return nullptr;
  }

  revng_log(Log,
            "Weaving " << Sources.size() << " predecessors of "
                       << Node->getName());

  // The predecessors of `Node` change
  revng_assert(Node->phis().empty());

  BasicBlock *Weave = BasicBlock::Create(Node->getContext(),
                                         Node->getName() + "_weave",
                                         Node->getParent());
  revng::IRBuilder Builder(Weave, (*CFGSource)->getTerminator()->getDebugLoc());
  Builder.CreateBr(Node);

  for (BasicBlock *Source : Sources) {
    if (hasCFGScopeGraphEdge(Source, Node))
      Source->getTerminator()->replaceSuccessorWith(Node, Weave);

    if (getScopeCloserTarget(Source) == Node) {
      SGBuilder.eraseScopeCloser(Source);
      SGBuilder.addScopeCloser(Source, Weave);
    }
  }

  return Weave;
}

/// Weaves the sets of successors of \p Candidate, in order.
///
/// Weaving a set of successors injects a new node between the candidate and
/// them, which becomes a successor of the candidate in their place. So, the
/// successors in each set are replaced by the successors of the candidate they
/// are currently reached through, which can be a node injected weaving a
/// previous set. If they end up being fewer than 2, or all the successors of
/// the candidate, there's nothing to weave.
///
/// \return true if something was woven
template<bool Dominator>
static bool weaveCandidate(const ScopeGraphBuilder &SGBuilder,
                           const WeavingCandidate &Candidate) {
  // For each of the original successors, the successor of the candidate through
  // which it's currently reached
  SmallVector<BasicBlock *, 4> ReachedThrough(Candidate.Successors.begin(),
                                              Candidate.Successors.end());

  bool Changed = false;
  for (const SmallBitVector &ToWeave : Candidate.ToWeave) {
    SmallSetVector<BasicBlock *, 4> Targets;
    for (unsigned Index : ToWeave.set_bits())
      Targets.insert(ReachedThrough[Index]);

    SmallPtrSet<BasicBlock *, 4> CurrentSuccessors(ReachedThrough.begin(),
                                                   ReachedThrough.end());
    if (Targets.size() < 2 or Targets.size() == CurrentSuccessors.size())
      continue;

    BasicBlock *Weave = nullptr;
    if constexpr (Dominator)
      Weave = weaveSuccessors(Candidate.Node, Targets);
    else
      Weave = weavePredecessors(SGBuilder, Candidate.Node, Targets);

    if (Weave == nullptr)
      continue;

    for (BasicBlock *&Successor : ReachedThrough)
      if (Targets.contains(Successor))
        Successor = Weave;

    Changed = true;
  }

  return Changed;
}

template<bool Dominator>
bool weave(Function &F) {
  // Post-dominator weaving needs a single exit
  revng_assert(Dominator or getSingleScopeGraphExit(F));

  SmallVector<WeavingCandidate> Candidates;
  Candidates = collectWeavingCandidates<Dominator>(F);
  if (Candidates.empty())
    return false;

  const ScopeGraphBuilder SGBuilder(&F);

  // Weaving a candidate changes only its edges to the successors it weaves, so
  // it doesn't affect what has been collected for the others
  bool Changed = false;
  for (const WeavingCandidate &Candidate : Candidates)
    Changed |= weaveCandidate<Dominator>(SGBuilder, Candidate);

  return Changed;
}

template<bool Dominator>
class WeavingPass : public llvm::PassInfoMixin<WeavingPass<Dominator>> {
public:
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM) {
    if (not weave<Dominator>(F))
      return llvm::PreservedAnalyses::all();

    return llvm::PreservedAnalyses::none();
  }
};

template class WeavingPass<true>;
template class WeavingPass<false>;

template<bool Dominator>
class WeavingLegacyPass : public llvm::FunctionPass {
public:
  static char ID;

public:
  WeavingLegacyPass() : llvm::FunctionPass(ID) {}

  bool runOnFunction(llvm::Function &F) override {
    bool Changed = weave<Dominator>(F);

    // We verify that the `ScopeGraph` has no blocks disconnected from the entry
    // block
    if (VerifyLog.isEnabled())
      revng_assert(not hasUnreachableBlocks(&F));

    return Changed;
  }

  void getAnalysisUsage(llvm::AnalysisUsage &AU) const override {}
};

template<>
char WeavingLegacyPass<true>::ID = 0;
template class WeavingLegacyPass<true>;

template<>
char WeavingLegacyPass<false>::ID = 0;
template class WeavingLegacyPass<false>;

static constexpr const char *DomFlag = "weave-dominators";
static RegisterPass<WeavingLegacyPass<true>> D(DomFlag, "Weaves dominators");

static constexpr const char *PostDomFlag = "weave-postdominators";
static RegisterPass<WeavingLegacyPass<false>> P(PostDomFlag,
                                                "Weaves post-dominators");
