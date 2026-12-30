[Home](README.md) · **Neural networks** · [Reinforcement learning](reinforcement-learning.md) · [Projections](projections.md)

# Neural networks

**A neural network learns from examples.** We show it many symbols together with good values for the reserved tones. After the training, it gives good values for symbols that it has never seen.

<p><img src="assets/neural-network.svg" width="100%" alt="A neural network. The data to send enters on the left, crosses the hidden layers, and the values for the reserved tones come out on the right."></p>

## How it works

1. **Prepare the examples.** A slower method, the teacher, finds good reserved tones for many random symbols.
2. **Guess.** The network receives the data of one symbol and proposes values for the reserved tones.
3. **Measure the error.** We compare the proposal with the answer of the teacher.
4. **Correct.** Each connection of the network changes a little, in the direction that makes the error smaller.
5. **Repeat** thousands of times.

The network then replaces the teacher. The teacher needs many rounds for each symbol, and the network needs only one pass.

## Try it

[`neural_network.py`](code/neural_network.py) trains a small network on 60,000 symbols with 16 subcarriers, 4 of them reserved. Then it tests the network on 5,000 new symbols.

<p><img src="assets/result-neural-network.svg" width="100%" alt="Average PAPR on new symbols: 6.0 dB with the reserved tones empty, 4.7 dB with the neural network and 4.1 dB with the teacher."></p>

The network recovers a good part of the gain, but not all of it. More examples and a larger network can bring it closer to the teacher.

## Be careful

Always test with data that was **not** used in the training. A network can memorize the examples and look perfect, and then fail with new symbols. This is the subject of the first paper below.

## Read more

- [PAPR Reduction in OFDM Systems Using Neural Networks: A Case Study on the Importance of Dataset Generalization](https://arxiv.org/abs/2602.06156), arXiv, 2026
- [Neural Network Approaches for PAPR Reduction in OFDM Systems](https://doi.org/10.1109/WCNPS69127.2025.11295864), WCNPS, 2025
- [PAPR Reduction Technique for Mobile Communication Systems Using Neural Networks](https://doi.org/10.1109/TLA.2025.11045671), IEEE Latin America Transactions, 2025, with [code](https://github.com/BiaSabrina/PAPR_Reduction_Code) and [dataset](https://github.com/BiaSabrina/PAPR_Reduction_NN_dataset)
- [Deep Learning](https://www.deeplearningbook.org), by Goodfellow, Bengio and Courville, a free online book

**Next lesson:** [Reinforcement learning](reinforcement-learning.md)
