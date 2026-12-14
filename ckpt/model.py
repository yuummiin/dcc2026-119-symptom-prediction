# model.py: 제출 inference.py가 이 파일의 Model을 불러옴 (Mission 4 최종 앙상블)
# 같은 폴더의 ensemble.json(멤버·가중치·동반 관계 보정)과 stop_policy.json(중단 정책)을 사용 (인터넷 불필요)
#   증상 확률 = 멤버 증상 확률의 가중 평균 → 동반 관계 보정
#              z = logit(p) + β × (p @ lift),  lift[c', c] = max(P(c | c') / P(c) - 1, 0)  (학습 데이터 정답 통계)
#              다른 증상 확률이 0이면 보정도 0 → 증상별 고정값 없음, 판정은 0.5 고정
#   멈출 확률 = Longstaff–Schwartz 중단 정책: 지금 멈추면 받을 점수 R̂ vs 기다리면 받을 점수 Ĉ, sigmoid(scale·(R̂−Ĉ))
#              특징 = 그 시점까지의 앙상블 확률 이력 10개 + hidden probe 3개(lovj·lov·kanana hidden state의 선형 예측 평균)
#              통화 전체 길이는 쓰지 않음 (학습 때 정답 점수를 만들 때만 사용), 판정은 0.5 고정
import importlib.util
import json
import os
import sys

import numpy as np


def _load_member_module(name, member_dir):
    """멤버 폴더의 model.py를 독립 모듈로 불러오기. 멤버마다 자기 폴더의 m4net.py를 쓰도록 캐시를 비움"""
    sys.modules.pop('m4net', None)
    sys.path.insert(0, member_dir)
    try:
        spec = importlib.util.spec_from_file_location(f'ens_member_{name}', os.path.join(member_dir, 'model.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if member_dir in sys.path:
            sys.path.remove(member_dir)
    return mod


class Model:
    def __init__(self, run_dir, device='cpu'):
        cfg = json.load(open(os.path.join(run_dir, 'ensemble.json'), encoding='utf-8'))
        self.members = []
        for m in cfg['members']:
            d = os.path.normpath(os.path.join(os.path.abspath(run_dir), m['path']))
            ent = dict(name=m['name'], w=float(m['weight']), stop=bool(m['stop']), hidden=bool(m.get('hidden', False)),
                       model=_load_member_module(m['name'], d).Model(d, device), h=None)
            if ent['hidden']:
                self._capture_hidden(ent)
            self.members.append(ent)
            print(f"[앙상블] {m['name']} 불러옴 (가중치 {m['weight']}, 중단 {m['stop']}, hidden {ent['hidden']})")
        self.w_sum = sum(m['w'] for m in self.members)
        self.beta = float(cfg['cooc_beta'])
        self.lift = np.asarray(cfg['cooc_lift'], np.float64)
        self.policy = None
        self.load_policy(os.path.join(run_dir, cfg.get('stop_policy', 'stop_policy.json')))
        self.reset()

    @staticmethod
    def _capture_hidden(ent):
        """멤버가 증상 헤드에 넣는 hidden state를 그대로 꺼내 둠 (추가 계산 없음)"""
        mm = ent['model']; orig = mm._probs
        def wrapped(h, *a, **k):
            ent['h'] = h.detach().float().cpu().numpy()
            return orig(h, *a, **k)
        mm._probs = wrapped

    def load_policy(self, path):
        if os.path.exists(path):
            self.policy = json.load(open(path, encoding='utf-8'))
            print(f"[앙상블] 중단 정책: {self.policy['name']} (probe 사용 {self.policy['use_probe']})")

    def reset(self):
        for m in self.members:
            m['model'].reset()
        self.hist_p, self.hist_s, self.hist_q = [], [], []

    # ---------- 증상 확률 ----------
    def _boost(self, P):
        P = np.asarray(P, np.float64); Q = np.clip(P, 1e-4, 1 - 1e-4)
        z = np.log(Q / (1 - Q)) + self.beta * (P @ self.lift)
        return (1 / (1 + np.exp(-z))).astype(np.float32)

    def _combine(self, ps, ss):
        P = sum(m['w'] * np.asarray(p, np.float64) for m, p in zip(self.members, ps)) / self.w_sum
        S = np.mean([np.asarray(s, np.float64).reshape(-1) for m, s in zip(self.members, ss) if m['stop']], axis=0)
        return self._boost(P), S

    # ---------- hidden probe ----------
    def _probe(self, H):
        """H: {멤버 이름: (t, hidden)} → probe 3개 값의 멤버 평균 (t, 3)"""
        out = []
        for name, pr in self.policy['probes'].items():
            out.append((H[name] - np.asarray(pr['mean'])) @ np.asarray(pr['coef']).T + np.asarray(pr['intercept']))
        return np.mean(out, 0)

    # ---------- Longstaff–Schwartz 중단 정책 ----------
    @staticmethod
    def _features(P, S):
        """P (t, 9) 앙상블 증상 확률 이력, S (t,) 멤버 멈출 확률 평균 이력 → 시점별 특징 (t, 10). 각 행은 그 시점까지의 정보만 사용"""
        P = np.asarray(P, np.float64); S = np.asarray(S, np.float64).reshape(-1)
        n = len(P); sets = P >= 0.5; t = np.arange(1, n + 1); srt = -np.sort(-P, 1)
        run = np.ones(n)
        for i in range(1, n):
            run[i] = run[i - 1] + 1 if (sets[i] == sets[i - 1]).all() else 1
        chg = np.r_[0, np.cumsum((sets[1:] != sets[:-1]).any(1))]
        ent = -(P * np.log(P + 1e-9) + (1 - P) * np.log(1 - P + 1e-9)).mean(1)
        prev = np.r_[0.0, P.max(1)[:-1]]
        X = np.c_[srt[:, 0], srt[:, 1], sets.sum(1), ent, srt[:, 0] - prev, np.minimum(run, 10) / 10, np.log(t),
                  np.maximum.accumulate(P.max(1)), chg / t, S]
        return X, run, sets.any(1)

    @staticmethod
    def _poly_ridge(X, r):
        """StandardScaler → PolynomialFeatures(2) → Ridge 를 numpy로 계산 (sklearn 버전과 무관)"""
        Z = (X - np.asarray(r['mean'])) / np.asarray(r['scale'])
        pw = np.asarray(r['powers'])
        F = np.prod(Z[:, None, :] ** pw[None, :, :], axis=2)
        return F @ np.asarray(r['coef']) + float(r['intercept'])

    def _stop(self, P, S, Q):
        pol = self.policy
        if pol is None:                                   # 정책 학습 전(학습용 수집 단계): 멤버 멈출 확률 평균
            return np.asarray(S, np.float32)
        X, run, nonempty = self._features(P, S)
        if pol['use_probe']:
            X = np.c_[X, Q]
        t = np.arange(1, len(X) + 1)
        z = pol['scale'] * (self._poly_ridge(X, pol['regR']) - self._poly_ridge(X, pol['regC']))
        prob = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        ok = (t >= pol['min_t']) & nonempty & (run >= pol['m'])
        return np.where(ok, prob, 0.0).astype(np.float32)

    # ---------- 추론 ----------
    def collect(self, utts):
        """통화 전체 → 멤버별 원본 출력 (중단 정책 학습용): {'P': {이름: (n, 9)}, 'S': {이름: (n,)}, 'H': {이름: (n, hidden)}}"""
        out = dict(P={}, S={}, H={})
        for m in self.members:
            if hasattr(m['model'], 'memo'):
                m['model'].memo = {}                      # hidden을 다시 꺼내도록 캐시 비움 (결과는 같음)
            p, s = m['model'].predict_call(utts)
            out['P'][m['name']] = np.asarray(p, np.float32); out['S'][m['name']] = np.asarray(s, np.float32).reshape(-1)
            if m['hidden']:
                out['H'][m['name']] = m['h']
        return out

    def predict_call(self, utts):
        """통화 전체 → 증상 확률 (n, 9), 멈출 확률 (n,). t번째 결과는 1~t번째 발화만 사용 (step과 같음)"""
        c = self.collect(utts)
        P, S = self._combine([c['P'][m['name']] for m in self.members], [c['S'][m['name']] for m in self.members])
        Q = self._probe(c['H']) if (self.policy and self.policy['use_probe']) else None
        return P, self._stop(P, S, Q)

    def step(self, utt):
        """발화 1개 → (증상 확률 9개, 멈출 확률)"""
        outs = [m['model'].step(utt) for m in self.members]
        P, S = self._combine([o[0][None] for o in outs], [np.array([o[1]]) for o in outs])
        self.hist_p.append(P[0]); self.hist_s.append(float(S[0]))
        if self.policy and self.policy['use_probe']:
            self.hist_q.append(self._probe({m['name']: m['h'] for m in self.members if m['hidden']})[0])
        Q = np.array(self.hist_q) if self.hist_q else None
        return P[0], float(self._stop(np.array(self.hist_p), np.array(self.hist_s), Q)[-1])
