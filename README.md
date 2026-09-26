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

## DQN architecture

The board is one-hot encoded into an 18x4x4 tensor (one channel per tile exponent, 0 through 17) rather than fed in as raw scaled numbers, so the network sees tile identity as categorical rather than continuous.

`QNet` runs three parallel convolution branches over that encoding: a 2x2 kernel for local merge adjacency, a 1x4 kernel that reads each full row at once, and a 4x1 kernel that reads each full column at once. Their outputs are flattened and concatenated, then passed through two hidden fully-connected layers (128 units each) before the final 4-action output. Legal-move masking is applied when computing the double-DQN target, so the network never bootstraps off an action that wasn't actually available in a given state.

## Training internals

By episode 34,000 (cumulative, across all training runs), mean eval score had peaked near 5,900 and median max tile had briefly reached 512. By episode 86,000, it had plateaued for over 50,000 episodes without recovering that peak, with median max tile stuck at 256. The following changes were introduced at that 86,000-episode point to address the plateau:

Training tracks two separate replay buffers: the main buffer, and a smaller `priority_buffer` that only collects transitions where a move produced a new highest tile for that game. Every batch samples a portion from `priority_buffer` so these rare, high-value transitions aren't drowned out by the much more common ordinary merges.

The learning rate drops by a configurable factor every `--lr-drop-every` episodes, and epsilon periodically gets kicked back up to `--epsilon-kick-value` every `--epsilon-kick-every` episodes regardless of how far it had decayed, to force fresh exploration if training has settled into a local optimum.

`dqn_weights.npz` always holds the latest weights (for `--resume`); `dqn_weights_best.npz` only gets overwritten when an eval's mean score beats the best ever recorded, with `dqn_weights_best.json` tracking that score across separate runs. This protects the best checkpoint from being lost if a later run regresses, which is exactly what happened between episode 34,000 and episode 86,000 above.

Also at that same ~86,000-episode point, `milestone_bonus` (the extra reward for reaching a new highest tile) was changed from the raw board exponent to `to_value(env.board.max())`, the actual tile value. Previously the bonus was a rounding error next to the ordinary merge reward from that same move (e.g. `10` vs `266` for reaching 1024); now it makes up roughly 80% of that move's shaped reward, so reaching a new milestone tile is a much stronger training signal than before.

## Goal and next steps

The near-term target is getting the DQN's median max tile reliably past the heuristic baseline's 512 (heuristic hits 1024 in only ~11% of games and 2048 in only 0.16%, out of 10,000 games), with 1024 as the next milestone after that and 2048 as the eventual stretch goal.

Once the trained network is playing reasonably well on its own, consider adding a simple expectimax layer on top of it (using the network's Q-values or the heuristic's evaluation function to score leaf boards a few moves ahead) rather than acting purely reactively off the raw Q-values. Reliably reaching 2048 as a median outcome likely needs some form of lookahead/search on top of the learned policy, not just a stronger reactive network.
