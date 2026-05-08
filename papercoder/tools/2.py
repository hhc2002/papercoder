import sys

def gcd(a, b):
    while b:
        a, b = b, a % b
    return a

def function(a, b, n):
    prev = -1
    for i in range(n):
        a = min(a, b) + gcd(a, b)
        if a == prev:  # 已稳定，后续不再变化
            break
        prev = a
    return a

t = 0
for line in sys.stdin:
    a = line.split()
    if t == 0:
        t += 1
        continue
    #x = long(a[0])#int 可能会溢出，改成 long 
    x = int(a[0])
    
    b = int(a[1])
    n = int(a[2])
    print(function(x, b, n))
