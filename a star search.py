import heapq
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import math

class MazeSolver:
    def __init__(self, maze, start, goal, heuristic_type="manhattan", allow_diagonal=True):
        self.maze = maze
        self.start = start
        self.goal = goal
        self.rows = len(maze)
        self.cols = len(maze[0])
        self.heuristic_type = heuristic_type
        self.allow_diagonal = allow_diagonal
        self.visited_order = []
        self.path = []

        if allow_diagonal:
            self.directions = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        else:
            self.directions = [(-1,0),(1,0),(0,-1),(0,1)]

    def heuristic(self, a, b):
        if self.heuristic_type == "euclidean":
            return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def solve(self):
        open_list = []
        heapq.heappush(open_list, (0, self.start))
        came_from = {}
        g_score = {self.start: 0}
        visited = set()

        while open_list:
            _, current = heapq.heappop(open_list)

            if current == self.goal:
                self.path = self.reconstruct(came_from, current)
                return self.path

            visited.add(current)
            self.visited_order.append(current)

            for d in self.directions:
                neighbor = (current[0]+d[0], current[1]+d[1])

                if 0 <= neighbor[0] < self.rows and 0 <= neighbor[1] < self.cols:
                    if self.maze[neighbor[0]][neighbor[1]] == 1:
                        continue

                    cost = math.sqrt(2) if abs(d[0]) + abs(d[1]) == 2 else 1
                    tentative_g = g_score[current] + cost

                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f = tentative_g + self.heuristic(neighbor, self.goal)
                        heapq.heappush(open_list, (f, neighbor))

        return None

    def reconstruct(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def print_maze(self):
        display = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                if (i, j) == self.start:
                    row.append("S")
                elif (i, j) == self.goal:
                    row.append("G")
                elif self.maze[i][j] == 1:
                    row.append("#")
                elif (i, j) in self.path:
                    row.append("*")
                else:
                    row.append(".")
            display.append(" ".join(row))
        print("\n".join(display))

    def animate(self):
        grid = np.array(self.maze)
        fig, ax = plt.subplots()
        ax.imshow(grid, cmap='gray_r')

        visited_x, visited_y = [], []
        path_x, path_y = [], []

        def update(frame):
            if frame < len(self.visited_order):
                v = self.visited_order[frame]
                visited_x.append(v[1])
                visited_y.append(v[0])
                ax.scatter(visited_x, visited_y, marker='.')
            elif self.path:
                idx = frame - len(self.visited_order)
                if idx < len(self.path):
                    p = self.path[idx]
                    path_x.append(p[1])
                    path_y.append(p[0])
                    ax.plot(path_x, path_y)
            return ax

        total_frames = len(self.visited_order) + len(self.path)
        ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=100, repeat=False)

        ax.scatter(self.start[1], self.start[0], marker='o')
        ax.scatter(self.goal[1], self.goal[0], marker='x')

        plt.title("A* Maze Solver Animation")
        plt.show()


maze = [
    [0,0,0,0,1,0,0,0,0,0],
    [1,1,0,0,1,0,1,1,1,0],
    [0,0,0,1,0,0,0,0,1,0],
    [0,1,1,1,0,1,1,0,0,0],
    [0,0,0,0,0,0,1,0,1,0],
    [1,1,1,1,1,0,1,0,1,0],
    [0,0,0,0,1,0,0,0,1,0],
    [0,1,1,0,1,1,1,0,1,0],
    [0,0,0,0,0,0,0,0,1,0],
    [0,1,1,1,1,1,1,0,0,0]
]

start = (0, 0)
goal = (9, 9)

solver = MazeSolver(maze, start, goal, heuristic_type="euclidean", allow_diagonal=True)

result = solver.solve()

if result:
    print("Path Found:", result)
else:
    print("No Path Found")

solver.print_maze()
solver.animate()
