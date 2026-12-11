# Ask, Verify, Teach: Deep RL

Pair number: · Partner 1: (name, student ID, AI tool) · Partner 2: (name, student ID, AI tool) · Partner 3 (group of 3 only):

## Warm-up (each partner, before comparing)

Partner 1:
W1. It gets a reward
W2. γ ≈ 0.56
W3. Next a cliff, there will be a higher chance that I would slip through a longer path.

Partner 2: W1 … W2 … W3 …

## Station A (Partner 1)

Explore: A1 … A2 … A3 …
Verify: (each checkable AI answer, ✅/❌ and why)
Summary (3 bullets):
Quiz question for Partner 2 (answer at the bottom of this file):

### Explore

--- 
A1. It reached the trophy first at episode 8. It reached the trophy in 10 of the last 10 at episode 32. It took 16 steps.
A2. S₀, A₀, R₁, S₁, A₁, R₂, S₂, A₂, R₃, S₃, A₃, R₄, S₄, A₄, R₅, S₅
A3. It switches from Feast later to Snack now at γ of 0.83.
at γ = 0.8
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.134 = 1.34
The agent prefers Snack now → short-sighted
at γ = 0.9
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.387 = 3.87
The agent prefers Feast later → far-sighted

---
### Verify

**1. G₀ Calculation**

I independently checked the AI's calculations using a calculator. Each discounted reward term was correct, and their sum was 11.511.

Result: ✅ Verified.

**2. Discount Factor (γ)**

I compared the AI's explanation with Slide 8. The demonstration supports the explanation that a lower γ places less importance on future rewards, while a higher γ gives more consideration to future rewards.

Result: ✅ Verified (after checking Slide 8).

**3. Trial and Error**

I observed the robot in Slide 5. Initially, it struggled to reach the trophy, but after more episodes, it became more consistent at reaching the goal. This supports the AI's explanation of trial and error in reinforcement learning.

Result: ✅ Consistent (after checking Slide 5).

### Summary

- **Learning through trial and error:** Reinforcement learning allows an agent to learn through repeated interactions with its environment. The robot on Slide 5 gradually learns to reach the trophy more consistently through multiple episodes.
- **Rewards and return:** An agent receives rewards after performing actions. The return (G_t) represents the total discounted future rewards, where each future reward is multiplied by a power of the discount factor (\gamma).
- **Discount factor (γ):** The discount factor determines how much the agent values future rewards compared to immediate rewards. A lower γ makes immediate rewards more attractive, while a higher γ makes delayed rewards more valuable. In Slide 8, γ = 0.8 favors Snack now, while γ = 0.9 favors Feast later.

### Quiz Question for Partner 2

**Question:** In reinforcement learning, what is the purpose of the discount factor (γ), and how does changing γ from 0.8 to 0.9 affect the agent's decision between Snack now and Feast later in Slide 8?

## Station B (Partner 2)

(same headings as Station A)

## Station C (Partner 1)

### Explore
C1.  For **s₈** and **Right** 100 times, **87** went as intended, **13** slipped · average reward **8.70**. For **s₃** and try **Right** 100 times,  **91** went as intended, **9** slipped · average reward **-0.91**. It is because it went to a wall more times than it went to a reward. 
C2. Right is 0.90, Up is 0.50, Left is 0.50, and Down is -0.57.
C3. At γ = 0.9, slip 10%,  V(s₁) = 6.96 with right and down, V(s₅) = 8.68 with right and down, V(s₈) = 9.78 with right.  When **s₆ is a cliff** is ticked, V(s₃) = 4.67 with left arrow.

### Verify

**1. Q-values Comparison with C2**

I compared the AI's calculated Q-values with the values recorded from the Slide 18 demonstration.

The AI calculated:
- Right = 9.00
- Up = 0
- Left = 0
- Down = 0

However, the demonstration produced:
- Right = 9.00
- Up = 0.50
- Left = 0.50
- Down = -0.57

The AI correctly calculated the value of moving Right. However, it incorrectly calculated the other three actions because it failed to account for all possible stochastic transitions.

For Up and Left, it overlooked the 5% probability of slipping into the goal, which contributes an additional expected reward of +0.50. For Down, it failed to account for the negative reward of hitting the boundary and the possibility of slipping into the goal.

**Result: ❌ Partially incorrect.** The AI correctly calculated Right but made mistakes in its calculations for Up, Left, and Down.

**2. Cliff Explanation (C3)**

I compared the AI's explanation with the Slide 19 demonstration.

The AI explained that without the cliff, moving Down from s₃ is preferable because it leads toward the goal. However, when s₆ becomes a cliff, moving Down becomes dangerous because entering s₆ results in a -10 reward. Moving Left becomes the safer option.

In the demonstration, after enabling the cliff, V(s₃) became 4.67 and the optimal action changed to Left.

**Result: ✅ Consistent.** The AI's explanation agrees with the observed change in the optimal policy.

**3. Terminal State and Future Value (Slide 18)**

The AI explained that reaching s₉ gives an immediate reward of +10, but because s₉ is a terminal state, there are no additional future rewards to collect. Therefore, its continuation value in the Bellman calculation is 0.

This distinguishes the immediate reward for entering the goal from the future value after reaching it.

**Result: ✅ Conceptually correct.** The explanation is consistent with the terminal-state principle demonstrated in Slide 18.
### Summary

- **Stochastic transitions:** Actions do not always produce the intended movement because there is a 10% chance of slipping. The expected reward depends on all possible outcomes, including reaching the goal or hitting a wall.
- **Bellman equation and value iteration:** The value of a state depends on the expected rewards and discounted future values of its possible next states. This allows the agent to determine which actions provide the highest expected return.
- **Optimal policy and cliffs:** The best action can change when the environment changes. In our demonstration, making s₆ a cliff caused the optimal action at s₃ to change from Down to Left because avoiding the -10 cliff penalty became more valuable.
### Quiz Question for Partner 2

**Question:** In Grid World, why did the optimal action at s₃ change from Down to Left after s₆ was marked as a cliff? Explain how the -10 cliff penalty affects the agent's decision.

## Station D (Partner 2)

(same headings)

## Teach-backs

For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

### **Station A — Partner 1 teaches Partner 2**
- **Claim checked:** A higher discount factor (γ) makes the agent value future rewards more compared to immediate rewards.
- **Slide:** 8
- **Result:** ✅
- **Listener initials:** HB

Quiz Answer:
The discount factor determines how much an agent values future rewards compared to immediate rewards. At γ = 0.8, the agent prefers Snack now because it values immediate rewards more. At γ = 0.9, it prefers Feast later because it gives more importance to future rewards.

Correct

### **Station C — Partner 1 teaches Partner 2**
- **Claim checked:** When state s₆ becomes a cliff, the optimal action at s₃ changes from Down to Left because entering the cliff gives a −10 penalty.
- **Slide:** 19
- **Result:** ✅
- **Listener initials:** HB

Quiz Answer: 
The optimal action changed because moving Down could lead to s₆, which now gives an immediate reward of -10 and terminates the episode. Moving Left became the safer option because it avoids the cliff and provides a higher expected return. Therefore, the agent chooses Left to maximize its expected reward.
Correct
## Catch the AI

Prompt: · What the AI said: · Why it's wrong (slide and numbers):

## Exit ticket (each partner alone, no AI)

Partner 1: 

**E1.** Name the four things in the agent–environment loop, and say which one is the agent’s **only** learning signal.
the four things are state, action, reward, and next state. The reward is the only learning signal.

**E2.** With γ = 0.9, is +10 three steps from now worth more or less than +8 right now? Show the multiplication.

It is worth less. 
We calculate the discounted reward: $$G = 10(0.9)^3$$ $$G = 10(0.729) = 7.29$$
Since 7.29 < 8, receiving +10 three steps later is worth less than receiving +8 right now.

**E3.** In one sentence: why did the agent on slide 19 avoid walking past the cliff even though the path is shorter?

because the potential of getting the -10 penalty makes that shorter route riskier and it considers it less valuable than taking a safer route. 

**E4.** Why can’t we store a Q-table for an Atari game played from pixels, and what replaces it?

Because an Atari game played from pixels is large, instead we can use a neural network, Q-network in particular to approximate the Q-values from the pixel input, rather than storing a separate value for every possible state.

Partner 2: E1 … E2 … E3 … E4 …

## Quiz answers

**Station A Quiz**
**Answer:**

The discount factor determines how much an agent values future rewards compared to immediate rewards. At γ = 0.8, the agent prefers Snack now because it values immediate rewards more. At γ = 0.9, it prefers Feast later because it gives more importance to future rewards.

Correct

**Station C Quiz**
**Answer:**
The optimal action changed because moving Down could lead to s₆, which now gives an immediate reward of -10 and terminates the episode. Moving Left became the safer option because it avoids the cliff and provides a higher expected return. Therefore, the agent chooses Left to maximize its expected reward.

Correct

