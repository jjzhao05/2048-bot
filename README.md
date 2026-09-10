# 2048-bot

A 2048 environment plus a few agents to play it.

## Play in your browser

Install the small UI dependency and run the app from this directory:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Choose a bot and press **Start** to watch the heuristic, DQN, or random agent play.

## Board representation

Internally the board stores tile exponents (1, 2, 3, ... representing 2, 4, 8, ...), not raw tile values. `game.to_value()` converts an exponent to its displayed tile value; the visual UI and CSV logs always show real tile values.

## Heuristic weights

`heuristic_agent.py` combines four terms (monotonicity, smoothness, empty cell count, max tile in corner) with weights 1.0, 0.1, 2.7, and 1.0 respectively. These weights are carried over from ovolve's 2048-AI (https://github.com/ovolve/2048-AI/blob/master/js/ai.js), not tuned for this implementation.
