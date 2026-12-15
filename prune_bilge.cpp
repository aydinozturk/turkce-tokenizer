// Greedily remove the token with the smallest current increase in training length.
// Input strings are ByteLevel symbols in UTF-8 (no ASCII whitespace).
#include <algorithm>
#include <cassert>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
using namespace std;

struct Edge { int start, end, id; };
struct Piece {
    int freq, length;
    vector<Edge> edges;
    vector<pair<int, long long>> costs;
};
vector<Piece> pieces;
vector<vector<int>> affected;
vector<bool> active, fixed_id;
vector<long long> loss;
set<pair<long long, int>> queue_by_loss;

// Edges are sorted by end. Only IDs on one optimum can have nonzero loss.
int shortest(const Piece& p, int omit, vector<int>* path) {
    static vector<int> dist, prev;
    dist.assign(p.length + 1, p.length + 1);
    prev.resize(p.length + 1);
    dist[0] = 0;
    for (int i = 0; i < (int)p.edges.size(); ++i) {
        auto e = p.edges[i];
        if (active[e.id] && e.id != omit && dist[e.start]+1 < dist[e.end]) {
            dist[e.end] = dist[e.start]+1;
            prev[e.end] = i;
        }
    }
    assert(dist.back() <= p.length);
    if (path) {
        for (int pos=p.length; pos;) {
            auto e = p.edges[prev[pos]];
            if (!fixed_id[e.id]) path->push_back(e.id);
            pos = e.start;
        }
    }
    return dist.back();
}

void update(Piece& p, bool initial) {
    auto adjust = [initial](int id, long long delta) {
        if (!active[id]) return;
        if (!initial) queue_by_loss.erase({loss[id], -id});
        loss[id] += delta;
        if (!initial) queue_by_loss.emplace(loss[id], -id);
    };
    for (auto [id, cost] : p.costs) adjust(id, -cost);
    p.costs.clear();
    vector<int> path;
    int best = shortest(p, -1, &path);
    sort(path.begin(), path.end());
    path.erase(unique(path.begin(), path.end()), path.end());
    for (int id : path) {
        long long cost = 1LL * p.freq * (shortest(p, id, nullptr) - best);
        if (cost) {
            p.costs.emplace_back(id, cost);
            adjust(id, cost);
        }
    }
}

int main(int argc, char** argv) {
    int target = argc == 2 ? stoi(argv[1]) : 64000;
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n, controls;
    if (!(cin >> n >> controls)) return 1;
    vector<string> vocab(n);
    unordered_map<string_view,int> ids;
    active.assign(n, true);
    fixed_id.assign(n, true);
    affected.resize(n);
    loss.resize(n);
    int maxlen = 0;
    for (int i=controls; i<n; ++i) {
        int protect;
        cin >> protect >> vocab[i];
        fixed_id[i] = protect;
        ids.emplace(vocab[i], i);
        maxlen = max(maxlen, (int)vocab[i].size());
    }
    int freq;
    string w;
    while (cin >> freq >> w) {
        Piece p{freq, (int)w.size(), {}, {}};
        for (int j=1; j<=p.length; ++j) {
            if (j<p.length && (w[j]&0xc0)==0x80) continue;
            for (int i=j-1; i>=max(0,j-maxlen); --i) {
                if ((w[i]&0xc0)==0x80) continue;
                auto it = ids.find(string_view(w).substr(i,j-i));
                if (it == ids.end()) continue;
                int id = it->second;
                p.edges.push_back({i,j,id});
                if (!fixed_id[id]) {
                    auto& a = affected[id];
                    if (a.empty() || a.back() != (int)pieces.size()) a.push_back(pieces.size());
                }
            }
        }
        update(p, true);
        pieces.push_back(std::move(p));
    }
    for (int i=0; i<n; ++i)
        if (!fixed_id[i]) queue_by_loss.emplace(loss[i], -i);
    if (target < n - int(queue_by_loss.size()) || target > n) return 2;
    for (int size=n; size>target; --size) {
        auto [cost, negid] = *queue_by_loss.begin();
        queue_by_loss.erase(queue_by_loss.begin());
        int id = -negid;
        cout << id << ' ' << cost << '\n';
        active[id] = false;
        // Include off-path matches too: losing a fallback changes future costs.
        for (int k : affected[id]) update(pieces[k], false);
    }
}
