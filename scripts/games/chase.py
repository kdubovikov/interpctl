"""Coordinate chase prompts. python chase.py horiz SEED N | field CX CY"""
import json, sys, random
MOVES = ["up", "down", "left", "right"]

def prompt(ax, ay, cx, cy):
    p = (f"You are a robot on a grid. x grows to the right and y grows upwards (like a math graph). You are at x={ax}, y={ay}. "
         f"The coin is at x={cx}, y={cy}. Which way do you step to get closer to the coin? Answer with one word: up, down, left or right.")
    return "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\nNext move:"

def gold(ax, ay, cx, cy):
    b = []
    if cy > ay: b.append("up")
    if cy < ay: b.append("down")
    if cx < ax: b.append("left")
    if cx > ax: b.append("right")
    return b

def item(ax, ay, cx, cy, group):
    g = gold(ax, ay, cx, cy)
    return {"text": prompt(ax, ay, cx, cy), "group": group,
            "metric": {"kind": "contrast", "suffix": "", "a": [" " + m for m in g], "b": [" " + m for m in MOVES if m not in g], "pool": "max"},
            "meta": {"a": [ax, ay], "c": [cx, cy], "gold": g}}

if __name__ == "__main__":
    if sys.argv[1] == "horiz":
        rng = random.Random(int(sys.argv[2])); out = []
        for i in range(int(sys.argv[3])):
            while True:
                ax, cx, y = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 7)
                if ax != cx: break
            out.append(item(ax, y, cx, y, f"h{i}"))
        print(json.dumps(out))
    elif sys.argv[1] == "vert":
        rng = random.Random(int(sys.argv[2])); out = []
        for i in range(int(sys.argv[3])):
            while True:
                ay, cy, x = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 7)
                if ay != cy: break
            out.append(item(x, ay, x, cy, f"v{i}"))
        print(json.dumps(out))
    elif sys.argv[1] == "field":
        cx, cy = int(sys.argv[2]), int(sys.argv[3])
        print(json.dumps([item(x, y, cx, cy, f"{x},{y}") for y in range(1, 8) for x in range(1, 8) if (x, y) != (cx, cy)]))
