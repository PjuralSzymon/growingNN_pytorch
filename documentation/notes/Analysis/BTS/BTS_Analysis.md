# Background

Give every action a finite starting score, the prescore, built from earlier searches, and let it decide which actions get analysed at all.
So we want to limit amount of actions with filetrign but we want to merge the idea of filetring to the simalution in a effitient way 
Filetring conflicts with simualtion since simualtion task is also to filter out wrong actions so the question is how to update our simulaiton. Our simualtion now is running tree search in a very nice form, but the problem is that in bigger models we ahve too many actions there should be a way to use previous information to make decision of which action to check in simaution better, we need to find a way to not really 'filter' but simualtion should by itself check previous results and know that some actions dont need to be scored.


# Implemenation view
I think we will need a new simulation build based on MCTS_2, initially try to limit yourself to only do cahnges in the new simualiton alg. Also make this alg as simialr to MCTS_2 as posisble

# Literature

Sutton and Barto, "Reinforcement Learning: An Introduction" (MIT Press, 2nd edition 2018).
2019	Xiao and colleagues put it into tree search (MENTS, "Maximum Entropy Monte-Carlo Planning").
2023	Painter and colleagues publish Boltzmann Tree Search ("Monte Carlo Tree Search with Boltzmann Exploration").

# Pseudocode:
Algorithm: simulation with prescoring
Input:  root (current model), 
        sf = score function,
        memory = scores remembered from earlier searches,
        measured_score_weight = 0.8   # 0: only the prescore counts, 1: only the measured score counts
        child_score_weight    = 0.5   # 0: children are ignored, 1: a child's score replaces the action's score
        temperature           = 1.0   # high: almost uniform choice, low: almost always the best candidate
Output: score S(a_i) for every root action

function SelectCandidate(node):
    if node.candidates not generated yet then
        node.candidates <- Generate(node)     # root: its actions; action: its children
        for each c in node.candidates do
            c.prescore <- Prescore(c, memory) # based on past results
    for each c in node.candidates do
        value(c) <- S(c) if c was scored, else c.prescore
        P(c) <- exp(value(c) / temperature) / sum of exp(value / temperature) over node.candidates
    return choose c from node.candidates with probability P(c)

function ScoreCandidate(c):
    return (1 - measured_score_weight) * c.prescore
         +      measured_score_weight  * sf(c)

Main:
1:  repeat for rollouts
2:      a_i <- SelectCandidate(root)
3:      if a_i was not scored yet then
4:          S(a_i) <- ScoreCandidate(a_i)
5:      else                                  # a_i already scored
6:          child_j <- SelectCandidate(a_i)
7:          S(child_j) <- ScoreCandidate(child_j)
8:          w <- child_score_weight ^ (d - 1) # d = depth of child_j: root actions 1, their children 2
9:          S(a_i) <- (1 - w) * S(a_i) + w * S(child_j)
10: until simulation budget ends              # stop condition assumed, not in the note


# Prescoring
For now the idea for creatign the prescore came from the old simulation results
and it can be set to the sum of:
 prescore_action_type × mean score of its action type from previous simulation
 prescore_action_type × mean score of actions on the same layer, 
 prescore_rand x random noice
 prescore_weight_count x some logic realted to other param we have which is  "weight_countW"
       If a weight_countW > 0 it means the user wants to make the netowrk as small as possible so we should check how much params a action is adding and in some way noramlize it maybe a procentage of the orignal model (params_after/params_before - 1)
       and then multiply it by: - prescore_weight_count * weight_countW * <the normalized value>
       If weight_countW <= 0 is less or equal to zero then it means the user dont care if a net will grow
       so we can use prescore_weight_count * weight_countW * <the normalized value> 

# To be reaserched

Amount of rollouts: 
The first expeirments should check what budet would be enought, proposition for now is:
  - 1 x all root actions but no more than 100  
  - 1.5 x all root actions but no more than 100 
  - 2 x all root actions but no more than 100
  - 1 x all root actions but no more than 50  
  - 1.5 x all root actions but no more than 50 
  - 2 x all root actions but no more than 50 


# What we know
- Score function configurations, how many epochs per score what settings for weights should be in prev expeirments
