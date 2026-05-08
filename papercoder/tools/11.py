import sys
t = 0
players = set()
for line in sys.stdin:
    a = line.split()
    if t == 0:
        n = int(a[0])
        record = [[0]*101 for _ in range(101)]
        totals = [0] * 101  # 每位选手的当前总分
        t = 1
        continue
    ai = int(a[0])
    bi = int(a[1])
    ci = int(a[2])
    old = record[ai][bi]
    if ci > old:
        totals[ai] += ci - old  # 只加差值，不重新sum
        record[ai][bi] = ci
    players.add(ai)
    my_score = totals[1]
    rank = 1
    for j in players:
        if totals[j] > my_score:
            rank += 1
    print(rank)


# ==================== 链表法对比 ====================
# 预先把所有 n 个选手插入链表（分数均为 0），初始顺序 1->2->...->n
# 每次某人分数涨了，把他往链表前面挪，挪过谁就更新 rank1
# rank1 始终等于"链表中在 player1 前面且分数严格大于 player1"的人数 + 1

def solve_v2(input_str):
    data = input_str.split()
    idx = 0
    n = int(data[idx]); idx += 1

    HEAD, TAIL = 0, n + 1
    nxt = [0] * (n + 2)
    prv = [0] * (n + 2)
    nxt[HEAD] = 1; prv[1] = HEAD
    for i in range(1, n + 1):
        nxt[i] = i + 1
        prv[i + 1] = i
    nxt[n] = TAIL; prv[TAIL] = n

    totals = [0] * (n + 2)
    record = [[0] * 101 for _ in range(n + 1)]
    rank1 = 1  # 初始全 0 分，rank1=1

    results = []
    while idx < len(data):
        ai = int(data[idx]); idx += 1
        bi = int(data[idx]); idx += 1
        ci = int(data[idx]); idx += 1

        old = record[ai][bi]
        if ci > old:
            totals[ai] += ci - old
            record[ai][bi] = ci

            # 把 ai 往前挪，直到前一个节点分数 >= 自己
            while prv[ai] != HEAD and totals[prv[ai]] < totals[ai]:
                node = prv[ai]          # ai 要越过的节点
                pp, nn = prv[node], nxt[ai]
                # pp <-> node <-> ai <-> nn  =>  pp <-> ai <-> node <-> nn
                nxt[pp] = ai;   prv[ai]   = pp
                nxt[ai] = node; prv[node] = ai
                nxt[node] = nn; prv[nn]   = node
                if node == 1: rank1 += 1  # 有人越过了 player1，rank 变差
                if ai   == 1: rank1 -= 1  # player1 自己向前，rank 变好

        results.append(rank1)

    return '\n'.join(map(str, results))


# ==================== 为什么快？ ====================
# 原版：每次查询都遍历所有已出现选手，O(Q * P)
# 链表版：rank1 在每次"交换"时同步更新，总交换次数 <= P^2（每人最多前移 P 步）
#         实际远小于此，查询本身 O(1)，整体接近 O(Q + 总交换数)

def gcd(a, b):
    if b == 0:
        return a
    else:
        return gcd(b, a % b)

def function(a, b, n):
    for _ in range(n):
        a = min(a, b) + gcd(a, b)
    return a