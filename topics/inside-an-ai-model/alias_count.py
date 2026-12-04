# alias_count.py
shared_table = [[1, 0], [0, 2], [3, 1]]  # 3x2 = 6 numbers
block_grid = [[2, 1], [0, 3]]            # 2x2 = 4 numbers

saved = {
    "embed": shared_table,               # entry lookup table
    "block_0": block_grid,
    "output": shared_table,              # same table, 2nd label
}

by_label = sum(len(r) for g in saved.values() for r in g)
distinct = {id(g): g for g in saved.values()}
real_total = sum(len(r) for g in distinct.values() for r in g)

print("counted by label:", by_label)
print("embed is output: ", saved["embed"] is saved["output"])
print("real total:      ", real_total)
