from collections import defaultdict


def all_single_crossing_domains(m):
    """
    Return all single-crossing domains for m alternatives via backtracking.

    A domain is a list of m*(m-1)//2 + 1 rankings starting from [0,1,...,m-1]
    and ending at [m-1,...,1,0], where each consecutive pair differs by one
    adjacent swap of a position pair (j, j+1) with left value < right value.
    """
    target = list(range(m - 1, -1, -1))
    all_domains = []

    def backtrack(domain):
        """
        Extend the partial domain by one swap at a time, branching over all
        eligible adjacent swaps (left < right), until the reverse ranking is reached.
        """
        current = domain[-1]
        if current == target:
            all_domains.append([r[:] for r in domain])
            return
        for j in range(m - 1):
            if current[j] < current[j + 1]:
                new = current[:]
                new[j], new[j + 1] = new[j + 1], new[j]
                domain.append(new)
                backtrack(domain)
                domain.pop()

    backtrack([list(range(m))])
    return all_domains


def count_top_dominance_dp(m):
    """
    Count single-crossing domains where some candidate is at the top of at
    least ceil(total_intervals / 2) intervals, using dynamic programming.

    State: perm -> {counts_tuple -> path_count}, where counts_tuple[c] is the
    number of times candidate c has been at the top along this path. Tracking
    the full joint count tuple avoids double-counting domains where two
    candidates both reach the threshold (possible when total_intervals is even).

    Returns (total_domains, valid_domains, zeros_hist) where zeros_hist[i] is the
    number of domains in which exactly i alternatives have a top-count of 0.
    """
    total_intervals = (m * (m - 1)) // 2 + 1
    half_intervals = (total_intervals + 1) // 2

    start_perm = tuple(range(m))
    initial_counts = [0] * m
    initial_counts[0] = 1  # candidate 0 is at top of the first interval

    current_level = {start_perm: {tuple(initial_counts): 1}}

    for _ in range((m * (m - 1)) // 2):
        next_level = defaultdict(lambda: defaultdict(int))
        for perm, count_data in current_level.items():
            for i in range(m - 1):
                if perm[i] < perm[i + 1]:
                    new_perm = list(perm)
                    new_perm[i], new_perm[i + 1] = new_perm[i + 1], new_perm[i]
                    new_perm = tuple(new_perm)
                    new_top = new_perm[0]
                    for counts, paths in count_data.items():
                        new_counts = list(counts)
                        new_counts[new_top] += 1
                        next_level[new_perm][tuple(new_counts)] += paths
        current_level = next_level

    end_perm = tuple(range(m - 1, -1, -1))
    final_data = current_level[end_perm]

    total = sum(final_data.values())
    valid = sum(
        paths for counts, paths in final_data.items()
        if max(counts) >= half_intervals
    )
    zeros_hist = [0] * m
    for counts, paths in final_data.items():
        zeros_hist[sum(1 for c in counts if c == 0)] += paths
    return total, valid, zeros_hist


def count_top_dominance_memoize(m):
    """
    Memoized version of count_top_dominance_brute. Uses top-down backtracking
    with a cache keyed on (perm, counts_tuple) to merge paths that reach the
    same state, avoiding redundant exploration.

    Returns (total_domains, valid_domains, zeros_hist).
    """
    total_intervals = (m * (m - 1)) // 2 + 1
    half_intervals = (total_intervals + 1) // 2
    target = tuple(range(m - 1, -1, -1))
    memo = {}

    def backtrack(perm, counts):
        if perm == target:
            z = sum(1 for c in counts if c == 0)
            zh = [0] * m
            zh[z] = 1
            return 1, (1 if max(counts) >= half_intervals else 0), tuple(zh)

        key = (perm, counts)
        if key in memo:
            return memo[key]

        total = 0
        valid = 0
        zeros_hist = [0] * m
        for i in range(m - 1):
            if perm[i] < perm[i + 1]:
                new_perm = list(perm)
                new_perm[i], new_perm[i + 1] = new_perm[i + 1], new_perm[i]
                new_perm = tuple(new_perm)
                new_counts = list(counts)
                new_counts[new_perm[0]] += 1
                sub_total, sub_valid, sub_zh = backtrack(new_perm, tuple(new_counts))
                total += sub_total
                valid += sub_valid
                for z in range(m):
                    zeros_hist[z] += sub_zh[z]

        result = (total, valid, tuple(zeros_hist))
        memo[key] = result
        return result

    initial_counts = [0] * m
    initial_counts[0] = 1
    total, valid, zeros_hist = backtrack(tuple(range(m)), tuple(initial_counts))
    return total, valid, list(zeros_hist)


def count_top_dominance_brute(m):
    """
    Count single-crossing domains where some candidate is at the top of at
    least ceil(total_intervals / 2) intervals, by enumerating all domains via
    backtracking and checking each one directly.

    Returns (total_domains, valid_domains).
    """
    total_intervals = (m * (m - 1)) // 2 + 1
    half_intervals = (total_intervals + 1) // 2

    domains = all_single_crossing_domains(m)
    total = len(domains)
    valid = 0
    for domain in domains:
        top_counts = [0] * m
        for ranking in domain:
            top_counts[ranking[0]] += 1
        if max(top_counts) >= half_intervals:
            valid += 1
    return total, valid


if __name__ == "__main__":
    printDomains = True
    for m in range(2, 5):
        domains = all_single_crossing_domains(m)
        print(f"m={m}: {len(domains)} domains")
        if printDomains:
            for domain in domains:
                txt = [(''.join([str(c) for c in d])) for d in domain]
                print(txt)

    print()
    print("m,total_intervals,half,total_domains,valid,ratio,zero_hist")
    for m in range(2, 6):
        dp_total, dp_valid, dp_zeros = count_top_dominance_dp(m)
        # bt_total, bt_valid, bt_zeros = count_top_dominance_brute(m)
        # match = dp_total == bt_total and dp_valid == bt_valid
        total_intervals = (m * (m - 1)) // 2 + 1
        half_intervals = (total_intervals + 1) // 2
        ratio = dp_valid / dp_total
        # check = "MATCH" if match else f"MISMATCH dp=({dp_total},{dp_valid}) bt=({bt_total},{bt_valid})"
        print(f"{m},{total_intervals},{half_intervals},{dp_total},{dp_valid},{ratio:.6f},{dp_zeros}")

    # print()
    # print("DP only (m=6):")
    # m = 6
    # total_intervals = (m * (m - 1)) // 2 + 1
    # half_intervals = (total_intervals + 1) // 2
    # total, valid, zeros = count_top_dominance_dp(m)
    # print(f"  m={m}: total_intervals={total_intervals}, half={half_intervals}, total={total}, valid={valid}, ratio={valid/total:.6f}, zeros={zeros}")
