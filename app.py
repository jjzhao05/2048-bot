"""Run with: streamlit run app.py"""

import base64

import streamlit as st

from game import Game2048Env, to_value
from moves import DOWN, LEFT, RIGHT, UP, move


COLOURS = {
    0: "#cdc1b4", 2: "#eee4da", 4: "#ede0c8", 8: "#f2b179",
    16: "#f59563", 32: "#f67c5f", 64: "#f65e3b", 128: "#edcf72",
    256: "#edcc61", 512: "#edc850", 1024: "#edc53f", 2048: "#edc22e",
}
MOVE_NAMES = ["↑", "→", "↓", "←"]
BOT_DESCRIPTIONS = {
    "Heuristic": "Scores legal moves for open space, ordered tiles, and keeping the largest tile in the bottom-right corner. Selects the highest-scoring move.",
    "DQN": "Encodes the board as tile-value channels and passes it through the trained neural network. Selects the legal move with the highest Q-value.",
    "Random": "Selects a legal move at random.",
}


def new_game():
    game = Game2048Env()
    game.reset()
    return game


def reset_game():
    st.session_state.game = new_game()
    st.session_state.best_score = st.session_state.get("best_score", 0)
    st.session_state.playing = False
    st.session_state.last_move = "—"
    st.session_state.last_action = None
    st.session_state.spawned = None
    st.session_state.moving_tiles = set()


def toggle_play():
    st.session_state.playing = not st.session_state.playing


def choose_move(bot, game):
    if bot == "Heuristic":
        from heuristic_agent import choose_action
    elif bot == "DQN":
        from dqn_agent import choose_action
    else:
        from random_agent import choose_action
    return choose_action(game)


def moving_tiles(board, action):
    """Return destination cells whose tile actually changes position this turn."""
    if action in (LEFT, RIGHT):
        lines = [[(row, col) for col in range(4)] for row in range(4)]
    else:
        lines = [[(row, col) for row in range(4)] for col in range(4)]
    if action in (RIGHT, DOWN):
        lines = [line[::-1] for line in lines]

    destinations = set()
    for line in lines:
        sources = [(position, board[position]) for position in line if board[position] != 0]
        source_index = destination_index = 0
        while source_index < len(sources):
            group = [sources[source_index]]
            if source_index + 1 < len(sources) and sources[source_index][1] == sources[source_index + 1][1]:
                group.append(sources[source_index + 1])
                source_index += 1
            destination = line[destination_index]
            if any(source[0] != destination for source in group):
                destinations.add(destination)
            source_index += 1
            destination_index += 1
    return destinations


def board_html(game):
    tiles = []
    slide = {0: "up", 1: "right", 2: "down", 3: "left"}.get(st.session_state.last_action, "")
    for index, exponent in enumerate(game.board.flat):
        value = to_value(exponent)
        colour = COLOURS.get(value, "#3c3a32")
        text_colour = "#776e65" if value in (0, 2, 4) else "#f9f6f2"
        position = divmod(index, 4)
        effect = "" if value == 0 else (
            "spawn" if position == st.session_state.spawned
            else f"slide-{slide}" if position in st.session_state.moving_tiles else ""
        )
        tiles.append(f'<div class="tile {effect}" style="background:{colour};color:{text_colour}">{value or ""}</div>')
    game_over = '<div class="game-over">Game<br>over</div>' if game.is_game_over() else ""
    return f'''<style>
      * {{ box-sizing: border-box; }} body {{ margin: 0; overflow: hidden; }}
      .board-wrap {{ margin: 0 auto; max-width: 500px; position: relative; width: 100%; }}
      .board {{ background: #bbada0; border-radius: 8px; display: grid; gap: 10px;
                grid-template-columns: repeat(4, minmax(0, 1fr)); grid-template-rows: repeat(4, minmax(0, 1fr));
                aspect-ratio: 1; padding: 10px; width: 100%; }}
      .tile {{ align-items: center; border-radius: 5px; display: flex; font: 800 clamp(1.3rem, 7vw, 2.55rem) Arial;
               justify-content: center; line-height: 1; min-width: 0; overflow: hidden; }}
      .game-over {{ align-items: center; background: rgba(238, 228, 218, .72); border-radius: 8px; color: #776e65;
                    display: flex; font: 800 3rem Arial; inset: 0; justify-content: center; line-height: 1.05;
                    position: absolute; text-align: center; text-transform: uppercase; }}
      .slide-up {{ animation: from-down .22s ease-out; }} .slide-right {{ animation: from-left .22s ease-out; }}
      .slide-down {{ animation: from-up .22s ease-out; }} .slide-left {{ animation: from-right .22s ease-out; }}
      .spawn {{ animation: appear .16s ease-out; }}
      @keyframes from-down {{ from {{ opacity: .55; transform: translateY(110%); }} }}
      @keyframes from-left {{ from {{ opacity: .55; transform: translateX(-110%); }} }}
      @keyframes from-up {{ from {{ opacity: .55; transform: translateY(-110%); }} }}
      @keyframes from-right {{ from {{ opacity: .55; transform: translateX(110%); }} }}
      @keyframes appear {{ from {{ opacity: 0; transform: scale(.35); }} }}
    </style><div class="board-wrap"><div class="board">{"".join(tiles)}</div>{game_over}</div>'''


def board_url(game):
    html = board_html(game).encode()
    return "data:text/html;base64," + base64.b64encode(html).decode()


st.set_page_config(page_title="2048 Bot", page_icon="2048", layout="centered")
st.markdown("""
<style>
  .block-container { max-width: 560px; padding-top: 2.5rem; }
  h1 { color: #776e65; font-size: 3.1rem !important; margin-bottom: 0 !important; }
  .score { background: #bbada0; border-radius: 5px; color: #eee4da; padding: 7px 15px;
          text-align: center; text-transform: uppercase; font-size: .7rem; font-weight: 700; height: 58px;
          box-sizing: border-box; font-variant-numeric: tabular-nums; overflow: hidden; }
  .score b { color: white; display: block; font-size: 1.3rem; margin-top: 2px; white-space: nowrap; }
  div[data-testid="stButton"] button { border-radius: 5px; background: #8f7a66; border: 0;
          color: white; font-weight: 700; height: 42px; }
  .stSlider [data-baseweb="slider"] > div { height: 10px; }
  .stSlider [role="slider"] { height: 26px; width: 26px; }
</style>
""", unsafe_allow_html=True)

if "game" not in st.session_state:
    reset_game()

st.title("2048 RL Bot")

bot = st.selectbox("Bot", ["Heuristic", "DQN", "Random"], on_change=reset_game)
st.caption(BOT_DESCRIPTIONS[bot])
delay = st.slider("Time between moves (seconds)", 0.1, 2.0, 0.3, 0.1)
start, reset = st.columns(2)
start.button("Stop" if st.session_state.playing else "Play", use_container_width=True,
             disabled=st.session_state.game.is_game_over(), on_click=toggle_play)
reset.button("New game", use_container_width=True, on_click=reset_game)


@st.fragment(run_every=delay)
def game_view():
    game = st.session_state.game
    if st.session_state.playing and not game.is_game_over():
        action = choose_move(bot, game)
        if action is not None:
            before = game.board.copy()
            moved, _, _ = move(before, action)
            st.session_state.moving_tiles = moving_tiles(before, action)
            game.step(action)
            st.session_state.best_score = max(st.session_state.best_score, game.score)
            st.session_state.last_move = MOVE_NAMES[action]
            st.session_state.last_action = action
            st.session_state.spawned = next(
                ((row, col) for row in range(4) for col in range(4)
                 if moved[row, col] == 0 and game.board[row, col] != 0),
                None,
            )

    if game.is_game_over():
        st.session_state.playing = False

    score, best, last_move = st.columns(3)
    score.markdown(f'<div class="score">Score<b>{game.score:,}</b></div>', unsafe_allow_html=True)
    best.markdown(f'<div class="score">Best score<b>{st.session_state.best_score:,}</b></div>', unsafe_allow_html=True)
    last_move.markdown(f'<div class="score">Last move<b>{st.session_state.last_move}</b></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.iframe(board_url(game), height=500)
    # The iframe is recreated on each timed refresh, so clear effects after one frame.
    st.session_state.moving_tiles = set()
    st.session_state.spawned = None


game_view()
