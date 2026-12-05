"""Tests for the V4 diagnostic variant and matched controls."""
import unittest
import numpy as np
from simulator import run,BASE,static_capacity,worst_capacity
from ablation_simulator import run_ablation
from controls import make_env
from experiments import GAMMAS

class AblationTests(unittest.TestCase):
    def test_diagonals_match_v3_exactly(self):
        env,_=make_env('local_swap',.95,1800)
        for g in GAMMAS:
            a=run('local_swap',1800,51,g,env=env);b=run_ablation(1800,51,g,g,env)
            for x,y in zip(a,b[:10]):np.testing.assert_array_equal(x,y)
    def test_stationary_controls(self):
        for load in [.7,.85,.95]:
            env,cap=make_env('stationary_matched',load,1200);swap,cap2=make_env('local_swap',load,1200)
            self.assertEqual(env[0],swap[0]);self.assertEqual(cap,cap2)
            self.assertAlmostEqual(env[0],load*worst_capacity('local_swap'))
            np.testing.assert_array_equal(env[1],np.broadcast_to(env[1][0],env[1].shape))
        own,cap=make_env('stationary_own',.95,1200);self.assertAlmostEqual(own[0],.95*static_capacity(BASE))
    def test_hybrids_conserve_and_reproduce(self):
        env,_=make_env('local_swap',.95,1800)
        for gm,gb in [(.999,1.),(1.,.999)]:
            a=run_ablation(1800,71,gm,gb,env);b=run_ablation(1800,71,gm,gb,env)
            self.assertEqual(a[2],a[3]);self.assertEqual(a[4],a[5]);self.assertEqual(len(a[1]),a[3]);self.assertTrue(np.all(a[0]>=0))
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_oracle_same_as_v3_and_zero_score_shortfall(self):
        env,_=make_env('local_swap',.95,1800)
        a=run('local_swap',1800,51,1.,env=env,oracle=True);b=run_ablation(1800,51,1.,1.,env,oracle=True)
        for x,y in zip(a,b[:10]):np.testing.assert_array_equal(x,y)
        np.testing.assert_allclose(b[-1][:,:,1:3],0,atol=1e-10)
    def test_effective_bonus_and_count(self):
        env,_=make_env('local_swap',.95,1800)
        a=run_ablation(1800,51,.999,1.,env);raw=a[-2][:,:,:,0];effective=a[-2][:,:,:,1]
        v=np.isfinite(raw);self.assertTrue(v.any());self.assertTrue(np.all(effective[v]>=0));self.assertTrue(np.all(effective[v]<=raw[v]+1e-6))
        self.assertTrue(np.all(a[-2][:,:,:,2][v]>=a[7][v]-1e-6))
if __name__=='__main__':unittest.main()
