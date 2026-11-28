# Reinforcement Learning for Algorithmic Trading
 
**WiDS (Winter in Data Science) | Analytics Club, IIT Bombay**
 
A four-week, beginner-friendly project in which participants build a trading agent that learns from experience using **reinforcement learning (RL)**. No finance background is needed, and no prior RL, NumPy or pandas experience is assumed. Every concept is introduced from scratch and practised through small, runnable exercises.
 
> **Honest by design.** The goal is not to build a money machine. Most published RL trading results do not survive realistic costs and out-of-sample testing. This project teaches RL and *honest evaluation*: every agent is compared against a buy-and-hold baseline, with transaction costs included.
 
---
 
## What you will learn
 
- Use **NumPy** and **pandas** for everyday data work
- Explain RL and how it differs from supervised learning
- Describe a trading problem as a **Markov Decision Process (MDP)**: state, action, reward, episode
- Read OHLCV stock data, compute returns, and understand why markets are hard to predict
- Build a trading environment with **Gymnasium** and train agents on it
- Evaluate strategies fairly: transaction costs, look-ahead bias, and baselines
---
 
## Roadmap
 
| Week | Theme | Status |
|---|---|---|
| **1** | Python foundations (NumPy, pandas), RL intuition, market basics, framing trading as an MDP | Available |
| **2** | MDPs, value functions, tabular Q-learning, and market features (returns, indicators such as RSI and MACD) | <!-- TODO: update status once uploaded --> Coming soon |
| **3** | Building the trading environment and Deep Q-Networks (DQN) | <!-- TODO: confirm topics --> Coming soon |
| **4** | <!-- TODO: add Week 4 theme (e.g. policy-gradient methods such as PPO, risk-adjusted rewards, final evaluation) --> | Coming soon |
 
---
 
## Repository structure
 
```
RL_for_Algorithmic_Trading_WIDS/
├── README.md
└── RL_for_Algorithmic_Trading_WIDS/
    └── Week 1/
        └── RL_Algo_Trading_Week1.ipynb
```
 
Each week lives in its own folder and is self-contained. New weeks are added as the project progresses.
 
---
 
## Week 1 at a glance
 
**Notebook:** [`RL_Algo_Trading_Week1.ipynb`](RL_for_Algorithmic_Trading_WIDS/Week%201/RL_Algo_Trading_Week1.ipynb)
 
| Part | Topic |
|---|---|
| **Part 0** | Python toolkit: NumPy arrays, returns, `cumprod`, random seeds; pandas Series and DataFrames, `pct_change`, `shift`, `rolling`, plotting |
| **Part 1** | What is RL? The agent-environment loop, return and discount factor, exploration vs exploitation (epsilon-greedy), RL vs other ML |
| **Part 2** | Stock market basics: OHLCV data, candlesticks, returns, positions, transaction costs, buy-and-hold, why markets are hard |
| **Part 3** | Framing trading as an MDP: designing the state, actions and reward, and spotting reward hacking |
| **Part 4** | Hands-on tasks: set up your environment, run CartPole in Gymnasium, download stock data with `yfinance`, simulate a random trader against buy-and-hold, and write an MDP design document |
 
The notebook also includes a suggested 7-day schedule, a weekly checklist, curated videos and readings, a self-check quiz with answers, an FAQ and a glossary.
 
**Main deliverable:** a 1 to 2 page **MDP write-up** describing the state, actions, reward, episode, costs, baseline and evaluation risks for your trading agent.
 
---
 
## Getting started
 
### Prerequisites
 
- Python **3.10 or newer**
- Basic Python (variables, loops, functions)
- Curiosity. NumPy, pandas and finance basics are covered in Week 1.
### Setup
 
```bash
# 1. Clone the repository
git clone https://github.com/Abk0003/RL_for_Algorithmic_Trading_WIDS.git
cd RL_for_Algorithmic_Trading_WIDS
 
# 2. Create and activate a virtual environment
python -m venv rl-trading-env
source rl-trading-env/bin/activate        # Windows: rl-trading-env\Scripts\activate
 
# 3. Install the libraries
pip install gymnasium numpy pandas matplotlib yfinance jupyter
 
# 4. Launch Jupyter
jupyter notebook
```
 
Then open the notebook for the current week and run the cells in order. The first code cell checks that everything is installed correctly.
 
> **Note:** Week 1 downloads data from Yahoo Finance through `yfinance`. If you are offline or Yahoo rate-limits you, the notebook automatically falls back to synthetic prices so you can keep working.
 
---
 
## How to work through each week
 
1. Read the text cells, then run the code cells with `Shift + Enter`.
2. Complete the **Your turn** cells. Break the code, change it and re-run it.
3. Write a few sentences for each **Reflect** prompt.
4. Finish the weekly deliverable and note down questions for the mentor session.
---
 
## Tools and libraries
 
Python, [Gymnasium](https://gymnasium.farama.org), NumPy, pandas, Matplotlib, [yfinance](https://github.com/ranaroussi/yfinance), Jupyter
 
*Later weeks may add further libraries (for example, an RL library for deep agents). They will be listed here when introduced.*
 
---
 
 
## Mentors
- Abhimanyu Kashyap
- Ruchir Padhye
  
Questions or a broken link? Reach out to us!
 
---
 
 
