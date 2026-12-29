#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
using namespace std;
mt19937 rng(2026);
int used[27], u[81][3];
string board(81, '.');
void toggle(int i, int v) {
  for (int j : u[i])
    used[j] ^= v;
}
int search(int limit, bool build = false) {
  int best = -1, n = 10, m = 0;
  for (int i = 0; i < 81; i++)
    if (board[i] == '.') {
      int mask = 1022 & ~(used[u[i][0]] | used[u[i][1]] | used[u[i][2]]);
      int size = __builtin_popcount(mask);
      if (!size)
        return 0;
      if (size < n) {
        n = size;
        m = mask;
        best = i;
        if (n == 1)
          break;
      }
    }
  if (best < 0)
    return 1;
  int a[9], count = 0, k = 0;
  while (m) {
    a[k++] = m & -m;
    m -= m & -m;
  }
  if (build)
    shuffle(a, a + k, rng);
  for (int j = 0; j < k && count < limit; j++) {
    int bit = a[j];
    toggle(best, bit);
    board[best] = '0' + __builtin_ctz(bit);
    count += search(limit - count, build);
    if (build && count)
      return 1;
    toggle(best, bit);
    board[best] = '.';
  }
  return count;
}
int main() {
  for (int i = 0; i < 81; i++) {
    u[i][0] = i / 9;
    u[i][1] = 9 + i % 9;
    u[i][2] = 18 + i / 27 * 3 + i % 9 / 3;
  }
  set<string> seen;
  cout << "family,clues,question,answer\n";
  for (int id = 0; id < 500;) {
    board.assign(81, '.');
    fill(used, used + 27, 0);
    search(1, true);
    string y = board;
    array<int, 81> order;
    iota(order.begin(), order.end(), 0);
    shuffle(order.begin(), order.end(), rng);
    int n = 81;
    string lines;
    for (int i : order) {
      int bit = 1 << (y[i] - '0');
      toggle(i, bit);
      board[i] = '.';
      if (search(2) != 1) {
        toggle(i, bit);
        board[i] = y[i];
        continue;
      }
      --n;
      if (n <= 45 && n % 5 == 0)
        lines +=
            to_string(id) + "," + to_string(n) + "," + board + "," + y + "\n";
      if (n == 25)
        break;
    }
    if (n == 25 && seen.insert(y).second) {
      cout << lines;
      id++;
    }
  }
}
