from dashi.analysis.embodied_proof_world import *
def arena(barrier=(1,0)):
    return Arena(Scene("ep",4,4,(0,0),(3,3),"red",((1,0),(1,1)),barrier,"map-a"))
def proposal(a,action):
    return Proposal("fly",action,a.observe().revision,"test")
def test_counterexample_and_revision():
    a=arena((1,1));o=a.observe();p=proposal(a,Action.RIGHT);c=check(o,p)
    assert c.decision==Decision.ABSTAIN and c.counterexamples==((1,0),)
    req=proof_request(o,c,proposition_ref="right-cell-clear")
    assert req["world_revision"]==o.revision and len(req["gaps"])==1
    assert not a.step(p)["executed"]
    assert a.step(proposal(a,Action.LOOK))["executed"]
    assert check(a.observe(),p).decision==Decision.ABSTAIN
    assert a.step(proposal(a,Action.RIGHT))["executed"]
def test_no_oracle_leak_and_rejection():
    a=arena((1,0));b=arena((1,1))
    assert a.views()==b.views()
    assert a.step(proposal(a,Action.LOOK))["executed"]
    assert b.step(proposal(b,Action.LOOK))["executed"]
    assert a.views()!=b.views()
    assert not a.step(proposal(a,Action.RIGHT))["executed"]
    assert not a.step(proposal(a,Action.LEFT))["executed"]
