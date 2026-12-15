# The idea

Give every action a finite starting score, the prescore, built from earlier searches, and let it decide which actions get analysed at all.
So we want to limit amount of actions with filetrign but we want to merge the idea of filetring to the simalution in a effitient way 
The things we found in fieltering should be used here another words filetring in old form is not working that good and it conflicts with simualtion since simualtion task is also to fieltr out wrong actions so the question is how to update our simulaiton. Our simualtion now is running tree search in a very nice form, but the problem is that in bigger models we ahve too many actions there should be a way to use previous information to make decision of which action to check in simaution better, we need to find a way to not really 'filter' but simualtion should by itself check previous results and know that some actions dont need to be scored.


# Implemenation view
I think we will need a new simulation build based on MCTS_2 Like MCTS_2_PRESCORE Probably also some changes realted to scoring but initially try to limit yourself to only do cahnges in the new  simualiton alg. Also make this alg as imialr to MCTS_2 as posisble


# Simulation general view

• Prescore, set when the tree is built: 
(This part needs the most of the reaserch but initial idea is:)
 0.1 × mean score of its action type, (I think param names should start with prescore_<name> so those 0.1 is configurable)
 0.1 × mean score of actions on the same layer, 
 0.01 x random noice
 0.1 x some logic realted to other param we have which is  "weight_countW": score_count_weights
       If a weight_countW > 0 it means the user wants to make the netowrk as small as possible so we should check how much params a action is adding and in some way noramlize it and then multiply it by: - prescore_weight_countW * weight_countW * <the normalized value>
       If weight_countW <= 0 is less or equal to zero then it means the user dont care if a net will grow
       so we can use prescore_weight_countW * weight_countW * <the normalized value> 
       
• Selection: unvisited children compete with their prescore instead of infinity.
• Budget: drop the "every root action" rule. Require a minimum number of rollouts 
(This part also seems like a important part for expeirments but let's say)
  1 x all root actions but no more than 100  
  1.5 x all root actions but no more than 100 
  2 x all root actions but no more than 100

  1 x all root actions but no more than 50  
  1.5 x all root actions but no more than 50 
  2 x all root actions but no more than 50 


# Risks
(Anlyse those breifly)

• It only pays off if action quality is fairly stable between generations. This can be checked from existing run logs first.
• Layer names change after insertions and deletions, so layer history needs pruning.


# Related work
(I don't know those papaers butsome other agent reccomended it so it is worth to anlayse those before implmentation)

• The pieces exist in game search. First-play urgency replaces basic UCT's infinite value for unvisited nodes, and Progressive History combines progressive bias with the history heuristic, which is nearly the prescore. (cs.ualberta.ca) (dke.maastrichtuniversity.nl)
• The closest tree is AlphaX, where a meta-network brings prior experience into an MCTS over architectures. (arxiv)
• The combination looks open. I found nothing that carries action statistics across generations of a network that changes between searches, with type-and-layer backoff and parameter pressure. This rests on abstracts, not full reads.
• Paper framing: cross-generation search memory under a changing model, not a new MCTS rule.
• Baselines: constant first-play urgency, Progressive History, a gradient-based prior, and an AlphaX-style predictor.