<p><img src="assets/banner.svg" width="100%" alt="PAPR reduction, explained. Three methods, three short lessons, with code you can run."></p>

4G and 5G send data over many subcarriers at the same time. This technique is called OFDM. When many subcarriers add up at the same instant, the signal has a high power peak. The **peak-to-average power ratio** (PAPR) measures how high this peak is:

$$\text{PAPR} = \frac{\text{highest power}}{\text{average power}}$$

High peaks are a problem because the power amplifier must be ready for them, and then it wastes energy during the rest of the time.

One solution is to **reserve a few subcarriers**. They carry no data, so we can fill them with any value. The right values cancel the peaks, and the data stays the same. The question is how to find these values. Each lesson shows one answer.

## Choose a lesson

<p align="center">
<a href="neural-networks.md"><img src="assets/method-nn.svg" width="264" alt="Neural networks: learn the best tones from data"></a>
<a href="reinforcement-learning.md"><img src="assets/method-rl.svg" width="264" alt="Reinforcement learning: improve each choice by reward"></a>
<a href="projections.md"><img src="assets/method-projections.svg" width="264" alt="Projections: meet every constraint step by step"></a>
</p>

## The three methods side by side

| | [Neural networks](neural-networks.md) | [Reinforcement learning](reinforcement-learning.md) | [Projections](projections.md) |
|---|---|---|---|
| **How it finds the values** | Copies good examples | Tries, and keeps what works | Follows the geometry of the problem |
| **What it needs before use** | Many solved examples | Many attempts | Nothing |
| **Work for each new symbol** | One pass through the network | One decision per tone | Many rounds |
| **Main care** | Test it with new data | Give it enough attempts | Choose a limit that can be reached |

## Run the code

You need Python and NumPy.

```bash
git clone https://github.com/BiaSabrina/papr-reduction-explained.git
cd papr-reduction-explained/code
pip install numpy
python projections.py
python reinforcement_learning.py
python neural_network.py
```

The first two examples finish in seconds. The neural network takes about two minutes. Each example uses a different and small OFDM symbol, so please do not compare the numbers of one lesson with another.

---

By [Bianca Sabrina](https://github.com/BiaSabrina), PhD student at Inatel.
