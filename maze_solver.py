
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import random, time, json, sqlite3
from collections import deque
import heapq

# --------------------------
# Database helper (SQLite)
# --------------------------
DB = "maze_solver.db"

def init_db():
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS maze_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        rows INTEGER,
        cols INTEGER,
        maze_json TEXT,
        algorithm TEXT,
        time_taken REAL,
        path_length INTEGER,
        solved_path_json TEXT,
        timestamp TEXT
    )
    """)
    conn.commit()
    conn.close()

def save_record(name, rows, cols, maze, algorithm, time_taken, path):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    maze_json = json.dumps(maze)
    path_json = json.dumps(path if path else [])
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
      INSERT INTO maze_records (name, rows, cols, maze_json, algorithm, time_taken, path_length, solved_path_json, timestamp)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (name, rows, cols, maze_json, algorithm, time_taken, len(path) if path else 0, path_json, ts))
    conn.commit()
    conn.close()

def list_records(limit=20):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("SELECT id, name, rows, cols, algorithm, time_taken, path_length, timestamp FROM maze_records ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

def load_record(record_id):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("SELECT maze_json, solved_path_json, rows, cols FROM maze_records WHERE id = ?", (record_id,))
    r = cur.fetchone()
    conn.close()
    if not r: return None
    maze = json.loads(r[0])
    path = json.loads(r[1])
    rows, cols = r[2], r[3]
    return maze, path, rows, cols

# --------------------------
# Maze utilities
# --------------------------
def generate_maze(rows, cols, density=0.3):
    # 1 = free cell, 0 = wall
    maze = [[1 if random.random() > density else 0 for _ in range(cols)] for _ in range(rows)]
    # ensure start and goal open
    maze[0][0] = 1
    maze[rows-1][cols-1] = 1
    return maze

def maze_to_text(maze):
    return "\n".join("".join(str(c) for c in row) for row in maze)

# --------------------------
# Neighbors helper
# --------------------------
DIRS_4 = [(0,1),(1,0),(-1,0),(0,-1)]

def neighbors(pos, maze):
    r,c = pos
    rows, cols = len(maze), len(maze[0])
    for dr,dc in DIRS_4:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols and maze[nr][nc] == 1:
            yield (nr, nc)

# --------------------------
# Algorithms
# Each algorithm yields visited nodes for visualization and returns path (list of coords) or None
# --------------------------
def bfs_search(maze, start, goal):
    # returns path, visited_order
    q = deque([start])
    parent = {start: None}
    visited_order = []
    while q:
        cur = q.popleft()
        visited_order.append(cur)
        if cur == goal:
            break
        for nb in neighbors(cur, maze):
            if nb not in parent:
                parent[nb] = cur
                q.append(nb)
    # reconstruct
    if goal not in parent:
        return None, visited_order
    path = []
    cur = goal
    while cur:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path, visited_order

def dfs_search(maze, start, goal):
    stack = [start]
    parent = {start: None}
    visited_order = []
    while stack:
        cur = stack.pop()
        if cur in visited_order:
            continue
        visited_order.append(cur)
        if cur == goal:
            break
        for nb in neighbors(cur, maze):
            if nb not in parent:
                parent[nb] = cur
                stack.append(nb)
    if goal not in parent:
        return None, visited_order
    path = []
    cur = goal
    while cur:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path, visited_order

def manhattan(a,b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def astar_search(maze, start, goal):
    rows, cols = len(maze), len(maze[0])
    open_set = []
    heapq.heappush(open_set, (manhattan(start,goal), 0, start))
    gscore = {start: 0}
    parent = {start: None}
    visited_order = []
    closed = set()
    while open_set:
        f, g, cur = heapq.heappop(open_set)
        if cur in closed:
            continue
        closed.add(cur)
        visited_order.append(cur)
        if cur == goal:
            break
        for nb in neighbors(cur, maze):
            tentative_g = g + 1
            if tentative_g < gscore.get(nb, 1e9):
                gscore[nb] = tentative_g
                parent[nb] = cur
                heapq.heappush(open_set, (tentative_g + manhattan(nb,goal), tentative_g, nb))
    if goal not in parent:
        return None, visited_order
    path=[]
    cur = goal
    while cur:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path, visited_order

def hill_climbing_search(maze, start, goal, max_steps=10000):
    # Greedy: pick neighbor that minimizes heuristic; may get stuck
    cur = start
    visited_order = [cur]
    parent = {cur: None}
    steps = 0
    while cur != goal and steps < max_steps:
        steps += 1
        nbrs = list(neighbors(cur,maze))
        if not nbrs:
            break
        nbrs = sorted(nbrs, key=lambda p: manhattan(p, goal))
        next_node = None
        for n in nbrs:
            if n not in visited_order:  # try unvisited
                next_node = n
                break
        if next_node is None:
            # all neighbors visited -> stuck
            break
        parent[next_node] = cur
        cur = next_node
        visited_order.append(cur)
    if cur != goal:
        return None, visited_order
    # reconstruct
    path=[]
    t = goal
    while t:
        path.append(t)
        t = parent[t]
    path.reverse()
    return path, visited_order

ALGO_MAP = {
    "BFS": bfs_search,
    "DFS": dfs_search,
    "A*": astar_search,
    "Hill Climbing": hill_climbing_search
}

# --------------------------
# GUI / Visualization
# --------------------------
CELL_SIZE = 25
PADDING = 2

class MazeApp:
    def __init__(self, root):
        self.root = root
        root.title("AI Maze Solver with SQL Maze Storage")
        self.rows = 15
        self.cols = 20
        self.maze = generate_maze(self.rows, self.cols, density=0.25)
        self.start = (0,0)
        self.goal = (self.rows-1, self.cols-1)
        self.canvas = tk.Canvas(root, width=self.cols*CELL_SIZE + 10, height=self.rows*CELL_SIZE + 10, bg="white")
        self.canvas.grid(row=0, column=0, rowspan=8, padx=10, pady=10)

        # Controls
        control_frame = ttk.Frame(root)
        control_frame.grid(row=0, column=1, sticky="nw", padx=10)

        ttk.Label(control_frame, text="Rows:").grid(row=0, column=0)
        self.rows_var = tk.IntVar(value=self.rows)
        ttk.Entry(control_frame, textvariable=self.rows_var, width=5).grid(row=0, column=1)

        ttk.Label(control_frame, text="Cols:").grid(row=1, column=0)
        self.cols_var = tk.IntVar(value=self.cols)
        ttk.Entry(control_frame, textvariable=self.cols_var, width=5).grid(row=1, column=1)

        ttk.Label(control_frame, text="Density (0-0.6):").grid(row=2, column=0, columnspan=2)
        self.density_var = tk.DoubleVar(value=0.25)
        ttk.Entry(control_frame, textvariable=self.density_var, width=8).grid(row=3, column=0, columnspan=2)

        ttk.Label(control_frame, text="Algorithm:").grid(row=4, column=0, sticky="w")
        self.algo_var = tk.StringVar(value="A*")
        algo_menu = ttk.Combobox(control_frame, textvariable=self.algo_var, values=list(ALGO_MAP.keys()), state="readonly", width=15)
        algo_menu.grid(row=5, column=0, columnspan=2, pady=(0,8))

        ttk.Button(control_frame, text="Generate Maze", command=self.generate_clicked).grid(row=6, column=0, columnspan=2, sticky="ew")
        ttk.Button(control_frame, text="Run Solver", command=self.run_clicked).grid(row=7, column=0, columnspan=2, sticky="ew", pady=(4,0))
        ttk.Button(control_frame, text="Save to DB", command=self.save_clicked).grid(row=8, column=0, columnspan=2, sticky="ew", pady=(6,0))
        ttk.Button(control_frame, text="History (Load)", command=self.history_clicked).grid(row=9, column=0, columnspan=2, sticky="ew", pady=(6,0))
        ttk.Button(control_frame, text="Clear Path", command=self.clear_path).grid(row=10, column=0, columnspan=2, sticky="ew", pady=(6,0))

        # Info
        self.info_label = ttk.Label(control_frame, text="Info: Ready", wraplength=180)
        self.info_label.grid(row=11, column=0, columnspan=2, pady=(8,0))

        self.draw_maze()

    def draw_maze(self, visited=None, path=None):
        self.canvas.delete("all")
        visited = set(visited or [])
        path = set(path or [])
        for r in range(self.rows):
            for c in range(self.cols):
                x0 = c*CELL_SIZE + PADDING
                y0 = r*CELL_SIZE + PADDING
                x1 = x0 + CELL_SIZE - PADDING*2
                y1 = y0 + CELL_SIZE - PADDING*2
                cell = self.maze[r][c]
                if (r,c) == self.start:
                    fill="green"
                elif (r,c) == self.goal:
                    fill="red"
                elif (r,c) in path:
                    fill="blue"
                elif (r,c) in visited:
                    fill="yellow"
                else:
                    fill="white" if cell==1 else "black"
                self.canvas.create_rectangle(x0,y0,x1,y1, fill=fill, outline="gray")

    def generate_clicked(self):
        try:
            r = int(self.rows_var.get())
            c = int(self.cols_var.get())
            d = float(self.density_var.get())
            if r<=1 or c<=1 or not (0<=d<=0.6):
                raise ValueError
        except:
            messagebox.showerror("Invalid input", "Enter valid rows/cols and density (0-0.6).")
            return
        self.rows, self.cols = r, c
        self.start = (0,0)
        self.goal = (r-1, c-1)
        self.maze = generate_maze(self.rows, self.cols, density=d)
        self.draw_maze()
        self.info_label.config(text=f"Generated {r}x{c} maze (density={d})")

    def run_clicked(self):
        algo_name = self.algo_var.get()
        algo_fn = ALGO_MAP[algo_name]
        start = self.start
        goal = self.goal
        # run and animate
        t0 = time.time()
        if algo_name == "Hill Climbing":
            path, visited = algo_fn(self.maze, start, goal)
        else:
            path, visited = algo_fn(self.maze, start, goal)
        t1 = time.time()
        time_taken = t1 - t0
        if path is None:
            self.info_label.config(text=f"{algo_name} failed to find a path (time {time_taken:.3f}s)")
            # animate visited
            self.animate_search(visited, None)
            return
        self.info_label.config(text=f"{algo_name} found path len={len(path)} time={time_taken:.3f}s")
        # animate visited then path
        self.animate_search(visited, path)
        # auto-save last run info for convenience
        self.last_run = dict(algorithm=algo_name, time=time_taken, path=path)

    def animate_search(self, visited_order, path):
        # Show visited nodes in sequence (fast) then final path (slower)
        visited_order = visited_order or []
        path = path or []
        # animate visited
        for i,pos in enumerate(visited_order):
            self.draw_maze(visited=visited_order[:i+1], path=[])
            self.root.update()
            # speed depends on maze size
            time.sleep(max(0.001, 0.01 - min(0.008, (self.rows*self.cols)/5000.0)))
        # animate path
        for i in range(1, len(path)+1):
            self.draw_maze(visited=visited_order, path=path[:i])
            self.root.update()
            time.sleep(0.03)
        # final draw
        self.draw_maze(visited=visited_order, path=path)

    def save_clicked(self):
        try:
            name = simpledialog.askstring("Save Maze", "Enter a name for this maze (optional):")
        except:
            name = None
        algo = getattr(self, "last_run", {}).get("algorithm", self.algo_var.get())
        time_taken = getattr(self, "last_run", {}).get("time", 0.0)
        path = getattr(self, "last_run", {}).get("path", [])
        save_record(name or "unnamed", self.rows, self.cols, self.maze, algo, time_taken, path)
        messagebox.showinfo("Saved", "Maze & result saved to database.")

    def history_clicked(self):
        rows = list_records(30)
        if not rows:
            messagebox.showinfo("History", "No history records found.")
            return
        # show a simple chooser
        win = tk.Toplevel(self.root)
        win.title("History")
        tree = ttk.Treeview(win, columns=("id","name","size","algo","time","pathlen","ts"), show="headings")
        tree.heading("id", text="ID")
        tree.heading("name", text="Name")
        tree.heading("size", text="Size")
        tree.heading("algo", text="Algo")
        tree.heading("time", text="Time(s)")
        tree.heading("pathlen", text="PathLen")
        tree.heading("ts", text="Timestamp")
        tree.column("id", width=40)
        tree.column("name", width=100)
        tree.column("size", width=80)
        tree.column("algo", width=80)
        tree.column("time", width=60)
        tree.column("pathlen", width=60)
        tree.column("ts", width=140)
        tree.grid(row=0, column=0, sticky="nsew")
        for r in rows:
            _id, name, r_, c_, algo, t, plen, ts = r
            tree.insert("", "end", values=(_id, name, f"{r_}x{c_}", algo, f"{t:.3f}", plen, ts))
        def on_double(e):
            sel = tree.selection()
            if not sel: return
            item = tree.item(sel[0])["values"]
            record_id = item[0]
            loaded = load_record(record_id)
            if loaded:
                maze, path, r_, c_ = loaded
                self.rows, self.cols = r_, c_
                self.rows_var.set(self.rows)
                self.cols_var.set(self.cols)
                self.maze = maze
                self.start = (0,0)
                self.goal = (self.rows-1, self.cols-1)
                self.draw_maze(path=path)
                win.destroy()
        tree.bind("<Double-1>", on_double)
        ttk.Label(win, text="Double-click a row to load that maze and path").grid(row=1, column=0, pady=6)

    def clear_path(self):
        self.draw_maze()
        self.info_label.config(text="Path cleared")

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    init_db()
    root = tk.Tk()
    app = MazeApp(root)
    root.mainloop()
