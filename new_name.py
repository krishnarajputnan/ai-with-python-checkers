import heapq
import math
import random
import threading
import time
import tkinter as tk
from tkinter import ttk


# ================= CHECKERS GAME STATE & RULES =================
class CheckersState:
    def __init__(self, board=None, turn="r", no_capture_moves=0, mandatory_capture=True):
        self.turn = turn  # 'r' = Red, 'b' = Black
        self.no_capture_moves = no_capture_moves
        self.mandatory_capture = mandatory_capture
        self.board = board if board is not None else self.create_initial_board()

    @staticmethod
    def create_initial_board():
        board = [["." for _ in range(8)] for _ in range(8)]
        for r in range(3):
            for c in range(8):
                if (r + c) % 2 == 1:
                    board[r][c] = "b"
        for r in range(5, 8):
            for c in range(8):
                if (r + c) % 2 == 1:
                    board[r][c] = "r"
        return board

    @staticmethod
    def get_directions(piece):
        if piece == "r":
            return [(-1, -1), (-1, 1)]
        if piece == "b":
            return [(1, -1), (1, 1)]
        return [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    def get_piece_jumps(self, r, c, piece, board):
        jumps = []
        for dr, dc in self.get_directions(piece):
            mr, mc, lr, lc = r + dr, c + dc, r + 2 * dr, c + 2 * dc
            if 0 <= lr < 8 and 0 <= lc < 8:
                mid = board[mr][mc]
                if mid != "." and mid.lower() != piece.lower() and board[lr][lc] == ".":
                    nb = [row[:] for row in board]
                    nb[r][c] = nb[mr][mc] = "."
                    promoted = (piece == "r" and lr == 0) or (piece == "b" and lr == 7)
                    np = piece.upper() if promoted else piece
                    nb[lr][lc] = np
                    if promoted:
                        jumps.append(([(r, c), (lr, lc)], [(mr, mc)]))
                    else:
                        sub = self.get_piece_jumps(lr, lc, np, nb)
                        if sub:
                            for path, caps in sub:
                                jumps.append(([(r, c)] + path, [(mr, mc)] + caps))
                        else:
                            jumps.append(([(r, c), (lr, lc)], [(mr, mc)]))
        return jumps

    def get_legal_moves(self):
        captures, simple = [], []
        for r in range(8):
            for c in range(8):
                piece = self.board[r][c]
                if piece != "." and piece.lower() == self.turn:
                    pj = self.get_piece_jumps(r, c, piece, self.board)
                    if pj:
                        captures.extend(pj)
                    if not (self.mandatory_capture and captures):
                        for dr, dc in self.get_directions(piece):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr][nc] == ".":
                                simple.append(([(r, c), (nr, nc)], []))
        if self.mandatory_capture:
            return captures if captures else simple
        return captures + simple

    def apply_move(self, move):
        path, captured = move
        nb = [row[:] for row in self.board]
        sr, sc = path[0]
        er, ec = path[-1]
        piece = nb[sr][sc]
        nb[sr][sc] = "."
        for cr, cc in captured:
            nb[cr][cc] = "."
        if piece == "r" and er == 0:
            piece = "R"
        elif piece == "b" and er == 7:
            piece = "B"
        nb[er][ec] = piece
        next_turn = "b" if self.turn == "r" else "r"
        next_no_cap = 0 if captured else self.no_capture_moves + 1
        return CheckersState(nb, next_turn, next_no_cap, self.mandatory_capture)

    def is_draw(self):
        return self.no_capture_moves >= 40

    def count_pieces(self):
        rm = rk = bm = bk = 0
        for row in self.board:
            for cell in row:
                if cell == "r": rm += 1
                elif cell == "R": rk += 1
                elif cell == "b": bm += 1
                elif cell == "B": bk += 1
        return rm, rk, bm, bk


# ================= HEURISTIC EVALUATION h(s) =================
def evaluate(state, player):
    score = 0.0
    for r in range(8):
        for c in range(8):
            piece = state.board[r][c]
            if piece == ".":
                continue
            sign = 1.0 if piece.lower() == player else -1.0
            val = 5.0 if piece.isupper() else 3.0
            if not piece.isupper():
                val += 0.5 * ((7 - r) if piece == "r" else r)
            if 2 <= r <= 5 and 2 <= c <= 5:
                val += 0.5
            if (piece == "r" and r == 7) or (piece == "b" and r == 0):
                val += 0.8
            score += sign * val
    return score


# =====================================================================
# ALGORITHM 1: MINIMAX WITH ALPHA-BETA PRUNING
# =====================================================================
def minimax_alpha_beta_move(state, depth=6):
    player = state.turn
    steps = [0]

    def alphabeta(curr, d, alpha, beta):
        steps[0] += 1
        moves = curr.get_legal_moves()

        # Terminal or depth-limit cutoff check
        if not moves:
            return (-10000.0 - d if curr.turn == player else 10000.0 + d), None
        if curr.is_draw():
            return 0.0, None
        if d == 0:
            return evaluate(curr, player), None

        # Order capture moves first to maximize pruning efficiency
        moves.sort(key=lambda m: len(m[1]), reverse=True)
        best_move = moves[0]

        if curr.turn == player:  # Maximizing player
            best_val = -math.inf
            for move in moves:
                val, _ = alphabeta(curr.apply_move(move), d - 1, alpha, beta)
                if val > best_val:
                    best_val, best_move = val, move
                alpha = max(alpha, best_val)
                if beta <= alpha:  # Beta cutoff (prune remaining branches)
                    break
            return best_val, best_move
        else:  # Minimizing opponent
            best_val = math.inf
            for move in moves:
                val, _ = alphabeta(curr.apply_move(move), d - 1, alpha, beta)
                if val < best_val:
                    best_val, best_move = val, move
                beta = min(beta, best_val)
                if beta <= alpha:  # Alpha cutoff (prune remaining branches)
                    break
            return best_val, best_move

    _, chosen_move = alphabeta(state, depth, -math.inf, math.inf)
    return chosen_move, steps[0], depth


# =====================================================================
# ALGORITHM 2: ITERATIVE DEEPENING SEARCH (IDS)
# =====================================================================
def iterative_deepening_move(state, time_limit=0.8, max_depth=9):
    player = state.turn
    legal_moves = state.get_legal_moves()
    if not legal_moves:
        return None, 0, 0

    deadline = time.perf_counter() + time_limit
    best_move = legal_moves[0]
    total_steps = [0]
    completed_depth = 1

    def depth_limited_search(curr, d, alpha, beta):
        if time.perf_counter() > deadline:
            raise TimeoutError()
        total_steps[0] += 1
        moves = curr.get_legal_moves()

        if not moves:
            return (-10000.0 - d if curr.turn == player else 10000.0 + d), None
        if curr.is_draw():
            return 0.0, None
        if d == 0:
            return evaluate(curr, player), None

        moves.sort(key=lambda m: len(m[1]), reverse=True)
        local_best = moves[0]

        if curr.turn == player:
            best_val = -math.inf
            for move in moves:
                val, _ = depth_limited_search(curr.apply_move(move), d - 1, alpha, beta)
                if val > best_val:
                    best_val, local_best = val, move
                alpha = max(alpha, best_val)
                if beta <= alpha:
                    break
            return best_val, local_best
        else:
            best_val = math.inf
            for move in moves:
                val, _ = depth_limited_search(curr.apply_move(move), d - 1, alpha, beta)
                if val < best_val:
                    best_val, local_best = val, move
                beta = min(beta, best_val)
                if beta <= alpha:
                    break
            return best_val, local_best

    # Progressively search depth 1, 2, 3, ... until time runs out
    for depth in range(1, max_depth + 1):
        try:
            _, candidate = depth_limited_search(state, depth, -math.inf, math.inf)
            if candidate is not None:
                best_move = candidate
                completed_depth = depth
        except TimeoutError:
            break

    return best_move, total_steps[0], completed_depth


# =====================================================================
# ALGORITHM 3: GREEDY BEST-FIRST SEARCH
# =====================================================================
def greedy_best_first_move(state):
    player = state.turn
    moves = state.get_legal_moves()
    if not moves:
        return None, 0, 0

    # Priority queue (min-heap using negated score to pop highest heuristic first)
    priority_queue = []
    for idx, move in enumerate(moves):
        next_state = state.apply_move(move)
        score = evaluate(next_state, player)
        heapq.heappush(priority_queue, (-score, idx, move))

    _, _, best_move = heapq.heappop(priority_queue)
    return best_move, len(moves), 1


# =====================================================================
# ALGORITHM 4: SIMULATED ANNEALING
# =====================================================================
def simulated_annealing_move(state, initial_temp=15.0, cooling_rate=0.88, iterations=60):
    player = state.turn
    moves = state.get_legal_moves()
    if not moves:
        return None, 0, 0
    if len(moves) == 1:
        return moves[0], 1, 1

    # Start with a random candidate move and evaluate its energy (heuristic)
    current_move = random.choice(moves)
    current_energy = evaluate(state.apply_move(current_move), player)
    best_move, best_energy = current_move, current_energy
    steps = 1
    temp = initial_temp

    for _ in range(iterations):
        if temp < 1e-4:
            break
        # Pick a random neighboring move and compare energy
        neighbor = random.choice(moves)
        neighbor_energy = evaluate(state.apply_move(neighbor), player)
        steps += 1
        delta = neighbor_energy - current_energy

        # Accept better moves always, or worse moves with probability exp(delta / T)
        if delta > 0 or random.random() < math.exp(delta / temp):
            current_move, current_energy = neighbor, neighbor_energy
            if current_energy > best_energy:
                best_move, best_energy = current_move, current_energy
        temp *= cooling_rate

    return best_move, steps, 1


DIFFICULTY_CONFIG = {
    "Easy": {"depth": 3, "ids_time": 0.20, "ids_max": 4, "sa_iter": 15},
    "Medium": {"depth": 5, "ids_time": 0.50, "ids_max": 6, "sa_iter": 35},
    "Hard": {"depth": 6, "ids_time": 0.90, "ids_max": 8, "sa_iter": 60},
    "Expert": {"depth": 7, "ids_time": 1.40, "ids_max": 10, "sa_iter": 100},
}

ALGORITHM_NAMES = [
    "Minimax + Alpha-Beta Pruning",
    "Iterative Deepening Search",
    "Greedy Best-First Search",
    "Simulated Annealing",
]


def run_algorithm(algo_name, state, difficulty):
    cfg = DIFFICULTY_CONFIG[difficulty]
    if algo_name == "Minimax + Alpha-Beta Pruning":
        return minimax_alpha_beta_move(state, depth=cfg["depth"])
    if algo_name == "Iterative Deepening Search":
        return iterative_deepening_move(state, time_limit=cfg["ids_time"], max_depth=cfg["ids_max"])
    if algo_name == "Greedy Best-First Search":
        return greedy_best_first_move(state)
    return simulated_annealing_move(state, iterations=cfg["sa_iter"])


BENCHMARK_ENGINES = {
    "Minimax + Alpha-Beta (D6)": lambda s: minimax_alpha_beta_move(s, depth=6),
    "Iterative Deepening (0.12s)": lambda s: iterative_deepening_move(s, time_limit=0.12, max_depth=9),
    "Greedy Best-First Search": greedy_best_first_move,
    "Simulated Annealing": lambda s: simulated_annealing_move(s, iterations=60),
}

BOARD_THEMES = {
    "Classic Wood": ("#F0D9B5", "#B58863", "#F6F669", "#85C1E9", "#2ECC71"),
    "Tournament Green": ("#EEEED2", "#769656", "#F6F669", "#BACA2B", "#3498DB"),
    "Ocean Blue": ("#EBF5FB", "#5499C7", "#F9E79F", "#AED6F1", "#2ECC71"),
    "Dark Slate": ("#BDC3C7", "#5D6D7E", "#F7DC6F", "#7FB3D5", "#2ECC71"),
}


def format_move(move):
    path, caps = move
    route = "->".join(f"{'ABCDEFGH'[c]}{8 - r}" for r, c in path)
    return f"{route} (x{len(caps)})" if caps else route


# ================= INTERACTIVE TKINTER GUI =================
class CheckersGUI:
    SQ = 66
    BOARD_PX = SQ * 8

    def __init__(self, root):
        self.root = root
        self.root.title("Checkers — Strategy Game & Algorithm Benchmark")
        self.root.resizable(False, False)

        self.human_color, self.comp_color = "r", "b"
        self.state = CheckersState()
        self.valid_moves, self.human_prefix, self.last_comp_path = [], [], []
        self.comp_thinking = self.game_over = self.benchmark_running = False
        self.game_id = 0
        self.stage_records = []
        self.last_winner_text = ""

        self.build_ui()
        self.new_game()

    def build_ui(self):
        tabs = ttk.Notebook(self.root)
        tabs.pack(fill=tk.BOTH, expand=True)
        self.play_tab = tk.Frame(tabs, bg="#ECF0F1")
        self.bench_tab = tk.Frame(tabs, bg="#ECF0F1")
        self.help_tab = tk.Frame(tabs, bg="#ECF0F1")
        tabs.add(self.play_tab, text="  Play vs. Computer  ")
        tabs.add(self.bench_tab, text="  Algorithm Benchmark  ")
        tabs.add(self.help_tab, text="  How to Play  ")
        self.build_play_tab()
        self.build_benchmark_tab()
        self.build_help_tab()

    # ---------- TAB 1: PLAY VS COMPUTER ----------
    def build_play_tab(self):
        bar1 = tk.Frame(self.play_tab, padx=10, pady=6, bg="#2C3E50")
        bar1.pack(fill=tk.X)
        tk.Label(bar1, text="Algorithm:", fg="white", bg="#2C3E50", font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.algo_var = tk.StringVar(value="Minimax + Alpha-Beta Pruning")
        ttk.Combobox(bar1, textvariable=self.algo_var, values=ALGORITHM_NAMES, state="readonly", width=25).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(bar1, text="Difficulty:", fg="white", bg="#2C3E50", font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.diff_var = tk.StringVar(value="Hard")
        ttk.Combobox(bar1, textvariable=self.diff_var, values=list(DIFFICULTY_CONFIG.keys()), state="readonly", width=8).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(bar1, text="Theme:", fg="white", bg="#2C3E50", font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.theme_var = tk.StringVar(value="Classic Wood")
        tb = ttk.Combobox(bar1, textvariable=self.theme_var, values=list(BOARD_THEMES.keys()), state="readonly", width=15)
        tb.pack(side=tk.LEFT, padx=(0, 10))
        tb.bind("<<ComboboxSelected>>", lambda _e: self.draw_board())
        tk.Button(bar1, text="Start / New Game", command=self.new_game, bg="#27AE60", fg="white", font=("Arial", 9, "bold"), relief=tk.FLAT, padx=9, pady=2).pack(side=tk.RIGHT)

        bar2 = tk.Frame(self.play_tab, padx=10, pady=5, bg="#34495E")
        bar2.pack(fill=tk.X)
        tk.Label(bar2, text="Your Color:", fg="white", bg="#34495E", font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.color_var = tk.StringVar(value="Red")
        ttk.Combobox(bar2, textvariable=self.color_var, values=["Red", "Black"], state="readonly", width=7).pack(side=tk.LEFT, padx=(0, 12))
        tk.Label(bar2, text="First Move:", fg="white", bg="#34495E", font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.first_turn_var = tk.StringVar(value="You")
        ttk.Combobox(bar2, textvariable=self.first_turn_var, values=["You", "Computer"], state="readonly", width=9).pack(side=tk.LEFT, padx=(0, 12))
        self.mandatory_var = tk.BooleanVar(value=True)
        tk.Checkbutton(bar2, text="Mandatory Capture Rule", variable=self.mandatory_var, bg="#34495E", fg="white", selectcolor="#2C3E50", activebackground="#34495E", activeforeground="white", font=("Arial", 9)).pack(side=tk.LEFT)
        tk.Button(bar2, text="View Search Report", command=self.show_game_summary, bg="#2980B9", fg="white", font=("Arial", 8, "bold"), relief=tk.FLAT, padx=8, pady=2).pack(side=tk.RIGHT)

        info = tk.Frame(self.play_tab, padx=10, pady=6, bg="#ECF0F1")
        info.pack(fill=tk.X)
        self.score_label = tk.Label(info, text="", bg="#ECF0F1", fg="#2C3E50", font=("Arial", 10, "bold"))
        self.score_label.pack(anchor="w")
        self.status_label = tk.Label(info, text="", bg="#ECF0F1", fg="#1A5276", font=("Arial", 10))
        self.status_label.pack(anchor="w")
        self.stats_label = tk.Label(info, text="Computer Stats: waiting for first move...", bg="#ECF0F1", fg="#555555", font=("Arial", 9))
        self.stats_label.pack(anchor="w")

        body = tk.Frame(self.play_tab, bg="#ECF0F1")
        body.pack(padx=10, pady=(0, 10))
        self.canvas = tk.Canvas(body, width=self.BOARD_PX, height=self.BOARD_PX, highlightthickness=0)
        self.canvas.pack(side=tk.LEFT)
        self.canvas.bind("<Button-1>", self.on_board_click)

        log_frame = tk.Frame(body, bg="#ECF0F1", padx=8)
        log_frame.pack(side=tk.RIGHT, fill=tk.Y)
        tk.Label(log_frame, text="Move History", bg="#ECF0F1", fg="#2C3E50", font=("Arial", 10, "bold")).pack(anchor="w")
        self.move_log = tk.Listbox(log_frame, width=32, height=29, font=("Consolas", 9), bg="white")
        self.move_log.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def flip(self, r, c):
        return (7 - r, 7 - c) if self.human_color == "b" else (r, c)

    def color_name(self, code):
        return "Red" if code == "r" else "Black"

    def new_game(self):
        self.game_id += 1
        self.human_color = "r" if self.color_var.get() == "Red" else "b"
        self.comp_color = "b" if self.human_color == "r" else "r"
        first = self.human_color if self.first_turn_var.get() == "You" else self.comp_color
        self.state = CheckersState(turn=first, mandatory_capture=self.mandatory_var.get())
        self.human_prefix, self.last_comp_path, self.stage_records = [], [], []
        self.comp_thinking = self.game_over = False
        self.last_winner_text = "Game in progress"
        self.valid_moves = self.state.get_legal_moves()
        self.move_log.delete(0, tk.END)
        self.stats_label.config(text="Computer Stats: waiting for first move...")
        self.update_status()
        self.draw_board()
        if self.state.turn == self.comp_color:
            self.start_computer_turn()

    def get_display_board(self):
        board = [row[:] for row in self.state.board]
        k = len(self.human_prefix)
        if k > 1:
            matching = [m for m in self.valid_moves if m[0][:k] == self.human_prefix]
            if matching:
                path, caps = matching[0]
                sr, sc = path[0]
                er, ec = path[k - 1]
                piece = board[sr][sc]
                board[sr][sc] = "."
                for cr, cc in caps[: k - 1]:
                    board[cr][cc] = "."
                board[er][ec] = piece
        return board

    def update_status(self):
        rm, rk, bm, bk = self.state.count_pieces()
        h_tot, h_k, c_tot, c_k = (rm + rk, rk, bm + bk, bk) if self.human_color == "r" else (bm + bk, bk, rm + rk, rk)
        h_col, c_col = self.color_name(self.human_color), self.color_name(self.comp_color)
        self.score_label.config(text=f"You ({h_col}): {h_tot} pcs ({h_k} K)    |    Computer ({c_col}): {c_tot} pcs ({c_k} K)")
        if self.game_over:
            return
        if self.state.turn == self.human_color:
            forced = self.state.mandatory_capture and bool(self.valid_moves) and bool(self.valid_moves[0][1])
            if len(self.human_prefix) > 1:
                self.status_label.config(text="Multi-jump in progress! Click the green dot to continue.")
            elif forced:
                self.status_label.config(text=f"Your turn ({h_col}) — Capture is mandatory! Click a gold-ringed piece.")
            else:
                self.status_label.config(text=f"Your turn ({h_col}) — Click one of your pieces to move.")
        else:
            self.status_label.config(text=f"Computer ({c_col}) is thinking — {self.algo_var.get()} [{self.diff_var.get()}]...")

    def draw_board(self):
        self.canvas.delete("all")
        light_c, dark_c, sel_c, last_c, tgt_c = BOARD_THEMES[self.theme_var.get()]
        board = self.get_display_board()
        k = len(self.human_prefix)
        selected_sq = self.human_prefix[-1] if k >= 1 else None
        targets, sources = set(), set()
        if self.state.turn == self.human_color and not self.game_over:
            if k == 0:
                sources = {m[0][0] for m in self.valid_moves}
            else:
                targets = {m[0][k] for m in self.valid_moves if m[0][:k] == self.human_prefix and len(m[0]) > k}
        forced = self.state.mandatory_capture and bool(self.valid_moves) and bool(self.valid_moves[0][1])

        for r in range(8):
            for c in range(8):
                dr, dc = self.flip(r, c)
                x1, y1, x2, y2 = dc * self.SQ, dr * self.SQ, (dc + 1) * self.SQ, (dr + 1) * self.SQ
                fill = light_c if (r + c) % 2 == 0 else dark_c
                if (r, c) in self.last_comp_path:
                    fill = last_c
                if (r, c) == selected_sq:
                    fill = sel_c
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="")
                if dr == 7:
                    self.canvas.create_text(x2 - 8, y2 - 8, text="ABCDEFGH"[c], fill="#333", font=("Arial", 7, "bold"))
                if dc == 0:
                    self.canvas.create_text(x1 + 8, y1 + 9, text=str(8 - r), fill="#333", font=("Arial", 7, "bold"))
                if (r, c) in targets:
                    self.canvas.create_oval(x1 + 20, y1 + 20, x2 - 20, y2 - 20, fill=tgt_c, outline="#1E8449", width=2)
                piece = board[r][c]
                if piece != ".":
                    p_fill, p_out = ("#C0392B", "#7B241C") if piece.lower() == "r" else ("#212F3D", "#0B1016")
                    ow = 4 if ((r, c) in sources and forced) else 3
                    if ow == 4:
                        p_out = "#F1C40F"
                    self.canvas.create_oval(x1 + 9, y1 + 9, x2 - 9, y2 - 9, fill=p_fill, outline=p_out, width=ow)
                    if piece.isupper():
                        self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text="K", fill="#F4D03F", font=("Arial", 18, "bold"))

    def on_board_click(self, event):
        if self.comp_thinking or self.game_over or self.state.turn != self.human_color:
            return
        dc, dr = event.x // self.SQ, event.y // self.SQ
        if not (0 <= dr < 8 and 0 <= dc < 8):
            return
        r, c = self.flip(dr, dc)
        k = len(self.human_prefix)

        if k == 0:
            if any(m[0][0] == (r, c) for m in self.valid_moves):
                self.human_prefix = [(r, c)]
                self.update_status()
                self.draw_board()
            return

        matching = [m for m in self.valid_moves if m[0][:k] == self.human_prefix and len(m[0]) > k and m[0][k] == (r, c)]
        if matching:
            self.human_prefix.append((r, c))
            complete = [m for m in matching if len(m[0]) == len(self.human_prefix)]
            if complete:
                self.commit_human_move(complete[0])
            else:
                self.update_status()
                self.draw_board()
            return

        if k == 1:
            self.human_prefix = [(r, c)] if (r, c) != self.human_prefix[0] and any(m[0][0] == (r, c) for m in self.valid_moves) else []
            self.update_status()
            self.draw_board()

    def commit_human_move(self, move):
        self.move_log.insert(tk.END, f"Your Move ({self.human_color.upper()}): {format_move(move)}")
        self.move_log.see(tk.END)
        self.state = self.state.apply_move(move)
        self.human_prefix = []
        self.valid_moves = self.state.get_legal_moves()
        self.draw_board()
        if not self.check_game_over():
            self.start_computer_turn()

    def start_computer_turn(self):
        self.comp_thinking = True
        self.update_status()
        gid, algo, diff, snap = self.game_id, self.algo_var.get(), self.diff_var.get(), self.state

        def worker():
            t0 = time.perf_counter()
            move, steps, depth = run_algorithm(algo, snap, diff)
            ms = (time.perf_counter() - t0) * 1000.0
            self.root.after(0, lambda: self.finish_computer_turn(gid, algo, diff, move, steps, depth, ms))

        threading.Thread(target=worker, daemon=True).start()

    def finish_computer_turn(self, gid, algo, diff, move, steps, depth, ms):
        if gid != self.game_id or self.game_over:
            return
        if move is None:
            self.comp_thinking = False
            self.check_game_over()
            return

        self.state = self.state.apply_move(move)
        self.last_comp_path = move[0]
        h_val = evaluate(self.state, self.comp_color)
        m_str = format_move(move)
        self.move_log.insert(tk.END, f"Computer Move ({self.comp_color.upper()}): {m_str}")
        self.move_log.see(tk.END)

        self.stage_records.append({
            "stage": len(self.stage_records) + 1, "move": m_str, "algo": f"{algo} ({diff})",
            "depth": depth, "steps": steps, "heuristic": h_val, "time_ms": ms,
        })
        self.stats_label.config(text=f"Computer Stats ({algo} - {diff}): Depth {depth} | Steps {steps} | Heuristic h(s) {h_val:+.2f} | {ms:.1f} ms")
        self.comp_thinking = False
        self.valid_moves = self.state.get_legal_moves()
        self.draw_board()
        if not self.check_game_over():
            self.update_status()

    def check_game_over(self):
        if self.state.is_draw():
            self.game_over = True
            self.last_winner_text = "Draw (40 moves without capture)"
            self.status_label.config(text=f"Game Over — {self.last_winner_text}.")
            self.show_game_summary()
            return True
        if not self.valid_moves:
            self.game_over = True
            winner = f"Computer ({self.color_name(self.comp_color)})" if self.state.turn == self.human_color else f"You ({self.color_name(self.human_color)})"
            self.last_winner_text = f"{winner} wins!"
            self.status_label.config(text=f"Game Over — {self.last_winner_text}")
            self.show_game_summary()
            return True
        return False

    def show_game_summary(self):
        win = tk.Toplevel(self.root)
        win.title("Game Search Report — Heuristics, Depths & Steps per Stage")
        win.geometry("780x450")
        win.configure(bg="#ECF0F1")
        hdr = tk.Frame(win, bg="#2C3E50", padx=14, pady=10)
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text=f"Result: {self.last_winner_text}", fg="white", bg="#2C3E50", font=("Arial", 12, "bold")).pack(anchor="w")

        if self.stage_records:
            n = len(self.stage_records)
            avg_d = sum(r["depth"] for r in self.stage_records) / n
            avg_s = sum(r["steps"] for r in self.stage_records) / n
            tot_s = sum(r["steps"] for r in self.stage_records)
            summary = f"Stages: {n}  |  Avg Depth: {avg_d:.2f}  |  Avg Steps/Move: {avg_s:.1f}  |  Total Steps: {tot_s}  |  Final h(s): {evaluate(self.state, self.comp_color):+.2f}"
        else:
            summary = "No computer moves recorded yet."
        tk.Label(hdr, text=summary, fg="#D5DBDB", bg="#2C3E50", font=("Arial", 9)).pack(anchor="w", pady=(3, 0))

        tf = tk.Frame(win, bg="#ECF0F1", padx=12, pady=10)
        tf.pack(fill=tk.BOTH, expand=True)
        cols = ("stage", "move", "algo", "depth", "steps", "h", "ms")
        tree = ttk.Treeview(tf, columns=cols, show="headings")
        for k, (t, w) in zip(cols, [("Stage #", 60), ("Computer Move", 120), ("Algorithm & Difficulty", 225), ("Depth", 70), ("Steps", 80), ("Heuristic h(s)", 95), ("Time (ms)", 75)]):
            tree.heading(k, text=t)
            tree.column(k, width=w, anchor="center" if k != "algo" else "w")
        vsb = ttk.Scrollbar(tf, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        for r in self.stage_records:
            tree.insert("", tk.END, values=(r["stage"], r["move"], r["algo"], r["depth"], r["steps"], f"{r['heuristic']:+.2f}", f"{r['time_ms']:.1f}"))
        tk.Button(win, text="Close Report", command=win.destroy, bg="#2C3E50", fg="white", font=("Arial", 9, "bold"), relief=tk.FLAT, padx=14, pady=4).pack(pady=(0, 10))

    # ---------- TAB 2: ALGORITHM BENCHMARK ----------
    def build_benchmark_tab(self):
        top = tk.Frame(self.bench_tab, padx=12, pady=10, bg="#2C3E50")
        top.pack(fill=tk.X)
        tk.Label(top, text="Round-Robin Algorithm Tournament (12 Games: Every Algorithm plays Red & Black)", fg="white", bg="#2C3E50", font=("Arial", 10, "bold")).pack(side=tk.LEFT)
        self.run_bench_btn = tk.Button(top, text="Run Benchmark", command=self.start_benchmark, bg="#27AE60", fg="white", font=("Arial", 10, "bold"), relief=tk.FLAT, padx=12, pady=3)
        self.run_bench_btn.pack(side=tk.RIGHT)
        self.bench_status = tk.Label(self.bench_tab, text="Click 'Run Benchmark' to compare Win Rate, Avg Depth, Avg Time, Avg Steps, and Heuristic Quality.", bg="#ECF0F1", fg="#1A5276", font=("Arial", 10), pady=8)
        self.bench_status.pack(fill=tk.X, padx=12)

        cols = ("algo", "wld", "wr", "depth", "ms", "steps", "h")
        self.tree = ttk.Treeview(self.bench_tab, columns=cols, show="headings", height=6)
        for k, (t, w) in zip(cols, [("Search Algorithm", 195), ("W / L / D", 80), ("Win Rate", 75), ("Avg Depth", 80), ("Avg Time (ms)", 100), ("Avg Steps", 95), ("Avg Heuristic", 95)]):
            self.tree.heading(k, text=t)
            self.tree.column(k, width=w, anchor="center" if k != "algo" else "w")
        self.tree.pack(fill=tk.X, padx=12, pady=(0, 12))

        tk.Label(self.bench_tab, text="Visual Comparison: Win Rate (%) & Avg Decision Time (ms)", bg="#ECF0F1", fg="#2C3E50", font=("Arial", 10, "bold")).pack(anchor="w", padx=12)
        self.chart_canvas = tk.Canvas(self.bench_tab, width=740, height=270, bg="white", highlightthickness=1, highlightbackground="#BDC3C7")
        self.chart_canvas.pack(padx=12, pady=(4, 12))

    def start_benchmark(self):
        if self.benchmark_running:
            return
        self.benchmark_running = True
        self.run_bench_btn.config(state=tk.DISABLED, text="Running...")
        threading.Thread(target=self.run_benchmark_worker, daemon=True).start()

    def run_benchmark_worker(self):
        names = list(BENCHMARK_ENGINES.keys())
        stats = {n: {"w": 0, "l": 0, "d": 0, "m": 0, "ms": 0.0, "steps": 0, "depth": 0, "h": 0.0} for n in names}
        matchups = [(a, b) for a in names for b in names if a != b]

        for idx, (red_n, blk_n) in enumerate(matchups, 1):
            self.root.after(0, lambda i=idx, r=red_n, b=blk_n: self.bench_status.config(text=f"Match {i}/{len(matchups)}: {r} (Red) vs. {b} (Black)..."))
            state, winner = CheckersState(mandatory_capture=True), "draw"
            for _ in range(160):
                if state.is_draw():
                    break
                if not state.get_legal_moves():
                    winner = "b" if state.turn == "r" else "r"
                    break
                cname = red_n if state.turn == "r" else blk_n
                t0 = time.perf_counter()
                move, steps, depth = BENCHMARK_ENGINES[cname](state)
                ms = (time.perf_counter() - t0) * 1000.0
                if move is None:
                    winner = "b" if state.turn == "r" else "r"
                    break
                prev = state.turn
                state = state.apply_move(move)
                s = stats[cname]
                s["m"] += 1; s["ms"] += ms; s["steps"] += steps; s["depth"] += depth; s["h"] += evaluate(state, prev)
            if winner == "r":
                stats[red_n]["w"] += 1; stats[blk_n]["l"] += 1
            elif winner == "b":
                stats[blk_n]["w"] += 1; stats[red_n]["l"] += 1
            else:
                stats[red_n]["d"] += 1; stats[blk_n]["d"] += 1

        self.root.after(0, lambda: self.show_benchmark_results(stats))

    def show_benchmark_results(self, stats):
        for row in self.tree.get_children():
            self.tree.delete(row)
        rows = []
        for name, s in stats.items():
            g = s["w"] + s["l"] + s["d"]
            wr = (s["w"] / g * 100.0) if g else 0.0
            m = s["m"] or 1
            self.tree.insert("", tk.END, values=(name, f"{s['w']} / {s['l']} / {s['d']}", f"{wr:.1f}%", f"{s['depth']/m:.2f}", f"{s['ms']/m:.2f}", f"{s['steps']/m:.1f}", f"{s['h']/m:+.2f}"))
            rows.append((name, wr, s["ms"] / m))

        self.chart_canvas.delete("all")
        max_ms = max(r[2] for r in rows) or 1.0
        colors = ["#2980B9", "#8E44AD", "#27AE60", "#E67E22"]
        self.chart_canvas.create_text(190, 20, text="Win Rate (%)", font=("Arial", 10, "bold"), fill="#2C3E50")
        self.chart_canvas.create_text(550, 20, text="Avg Decision Time (ms)", font=("Arial", 10, "bold"), fill="#2C3E50")
        for i, (name, wr, avg_ms) in enumerate(rows):
            y, col = 55 + i * 52, colors[i % len(colors)]
            self.chart_canvas.create_text(15, y, text=name.split(" (")[0], anchor="w", font=("Arial", 8, "bold"), fill="#333")
            bw = int((wr / 100.0) * 180)
            self.chart_canvas.create_rectangle(150, y - 10, 150 + max(bw, 2), y + 10, fill=col, outline="")
            self.chart_canvas.create_text(157 + bw, y, text=f"{wr:.0f}%", anchor="w", font=("Arial", 8), fill="#2C3E50")
            mw = int((avg_ms / max_ms) * 180)
            self.chart_canvas.create_rectangle(450, y - 10, 450 + max(mw, 2), y + 10, fill=col, outline="")
            self.chart_canvas.create_text(457 + mw, y, text=f"{avg_ms:.1f} ms", anchor="w", font=("Arial", 8), fill="#2C3E50")

        self.bench_status.config(text="Benchmark complete!")
        self.run_bench_btn.config(state=tk.NORMAL, text="Run Benchmark")
        self.benchmark_running = False

    # ---------- TAB 3: HOW TO PLAY ----------
    def build_help_tab(self):
        hdr = tk.Frame(self.help_tab, padx=14, pady=10, bg="#2C3E50")
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text="How to Play Checkers & Search Algorithm Guide", fg="white", bg="#2C3E50", font=("Arial", 11, "bold")).pack(anchor="w")
        box = tk.Text(self.help_tab, wrap=tk.WORD, bg="white", fg="#2C3E50", font=("Arial", 10), padx=16, pady=12, relief=tk.FLAT)
        box.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)
        box.tag_configure("h", font=("Arial", 11, "bold"), foreground="#1A5276", spacing1=8, spacing3=3)
        guide = [
            ("1. Objective\n", "Capture all of the Computer's pieces or block them so they have no legal moves left.\n"),
            ("2. Customizing Your Game\n", "• Algorithm & Difficulty: Choose Minimax + Alpha-Beta, Iterative Deepening, Greedy Best-First, or Simulated Annealing, and scale search depth with Easy/Medium/Hard/Expert.\n• Theme, Color & First Move: Switch board themes live, pick Red or Black (board flips to your perspective), and decide who moves first.\n• Mandatory Capture Rule: Enabled by default (official rules); uncheck for optional captures.\n"),
            ("3. Movement, Capturing & Kinging\n", "• Men move diagonally forward 1 square; jump over an adjacent enemy piece to capture (chained multi-jumps are required).\n• Reaching the far opposite row promotes a piece to a King ('K'), which moves and captures both forward and backward.\n• 40 consecutive half-moves without a capture ends in a draw.\n"),
            ("4. Controls & End-of-Game Report\n", "• Click a piece (yellow), then click a green dot to move. Gold rings indicate mandatory captures; light blue marks the Computer's last move.\n• When a game ends (or via 'View Search Report'), a table lists the heuristic h(s), depth searched, and steps required at every Computer stage.\n"),
        ]
        for heading, body in guide:
            box.insert(tk.END, heading, "h")
            box.insert(tk.END, body)
        box.config(state=tk.DISABLED)


if __name__ == "__main__":
    root = tk.Tk()
    CheckersGUI(root)
    root.mainloop()