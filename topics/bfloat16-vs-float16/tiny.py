# tiny.py
import struct
def f16(x):                    # store as float16, read it back
    return struct.unpack("<e", struct.pack("<e", x))[0]
x = 1.0
while f16(x) != 0:             # halve until float16 holds 0
    last, x = f16(x), x / 2
print("smallest float16 above 0:", last)
print("0.00000001 as float16:   ", f16(0.00000001))
