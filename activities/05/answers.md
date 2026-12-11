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

(same headings)

## Station D (Partner 2)

(same headings)

## Teach-backs

For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

## Catch the AI

Prompt: · What the AI said: · Why it's wrong (slide and numbers):

## Exit ticket (each partner alone, no AI)

Partner 1: E1 … E2 … E3 … E4 …
Partner 2: E1 … E2 … E3 … E4 …

## Quiz answers
