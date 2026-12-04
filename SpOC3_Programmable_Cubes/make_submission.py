"""Krijon skedaret JSON per ngarkim ne https://optimize.esa.int/submit (formati zyrtar i ESA)."""
import json, sys, numpy as np
MAX = {'iss': 6000, 'jwst': 30000, 'enterprise': 100000}
for prob, fn in [('iss', 'ISS_x.npy'), ('jwst', 'JWST_x.npy'), ('enterprise', 'Enterprise_x.npy')]:
    try:
        x = np.load(fn)
    except FileNotFoundError:
        continue
    full = np.full(2 * MAX[prob] + 1, -1, dtype=np.int64)  # kromozomi i plote, i mbushur me -1
    full[:len(x)] = x
    d = {'decisionVector': full.tolist(), 'problem': prob, 'challenge': 'spoc-3-programmable-cubes',
         'name': 'greedy-bfs', 'description': 'Greedy BFS fill + evict/relay/perturb with lookahead'}
    with open(f'submission_{prob}.json', 'w') as f:
        json.dump([d], f)
    print('wrote', f'submission_{prob}.json')
