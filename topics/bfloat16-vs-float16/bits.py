# bits.py
b = "1011110100000001"         # one bfloat16 number's 16 bits
sign, exponent, fraction = b[0], b[1:9], b[9:]
power = int(exponent, 2) - 127         # where the point goes
digits = 1 + int(fraction, 2) / 128    # 1, then 7 bits after
value = (-1 if sign == "1" else 1) * digits * 2.0 ** power
print("sign", sign, " exponent", exponent,
      " fraction", fraction)
word = "minus" if sign == "1" else "plus"
print(word, digits, "times 2 to the", power)
print("=", value)
