[Home](README.md) · [Neural networks](neural-networks.md) · **Reinforcement learning** · [Projections](projections.md)

# Reinforcement learning

**An agent learns by trying.** Nobody shows it the right answer. It makes a choice, receives a reward, and slowly prefers the choices that gave good rewards.

<p><img src="assets/reinforcement-learning.svg" width="100%" alt="The learning loop. The agent fills a reserved tone in the signal, and the signal returns a reward when the PAPR goes down."></p>

## The words you need

| Word | Meaning here |
|---|---|
| **State** | What the agent sees: the data, and the tones already filled |
| **Action** | The value that it puts in the next reserved tone |
| **Reward** | A number that is higher when the PAPR is lower |
| **Policy** | The rule that says which action to take in each state |

## How it works

1. **Look** at the state.
2. **Choose** an action. Most of the time the agent takes the best action it knows. Sometimes it takes a random one, to discover something better.
3. **Receive** the reward.
4. **Update** its opinion about that action.

Our example uses **Q-learning**. The agent keeps a table with a score $Q$ for each action $a$ in each state $s$. After each action it corrects the score a little:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \max_{a'} Q(s',a') - Q(s,a) \right]$$

Here $r$ is the reward, $s'$ is the next state and $\alpha$ is the size of the correction.

## Try it

In [`reinforcement_learning.py`](code/reinforcement_learning.py) the agent fills two reserved tones, one after the other. The symbol has 8 subcarriers, so we can also test every option and find the best possible answer.

<p><img src="assets/result-reinforcement-learning.svg" width="100%" alt="The average PAPR of the agent starts near 5 dB and reaches 3.0 dB, the best possible value, before 60,000 attempts."></p>

At first the agent is worse than leaving the tones empty. After about 30,000 attempts it finds the best choice, and nobody told it the answer.

## Be careful

A table works only for small problems. With 64 subcarriers there are far too many states to list, so a neural network takes the place of the table. This is called **deep reinforcement learning**.

## Read more

- [Reinforcement Learning to Reduce PAPR in Communication Systems](https://doi.org/10.1109/WCNPS69127.2025.11295904), WCNPS, 2025
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), by Sutton and Barto, a free online book

**Next lesson:** [Projections](projections.md)
