# nested_shapes.py
batch = [
    [[1, 0, 2, 5], [3, 1, 0, 0], [2, 2, 1, 4]],  # prompt 0
    [[1, 0, 2, 5], [3, 1, 0, 0], [7, 0, 3, 1]],  # prompt 1
]

prompts = len(batch)
positions = len(batch[0])
width = len(batch[0][0])

print("batch (prompts):  ", prompts)
print("position (tokens):", positions)
print("width (per token):", width)
print("shape:            ", (prompts, positions, width))
print("prompt 1, pos 2:  ", batch[1][2])
