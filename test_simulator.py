import unittest
import numpy as np
from simulator import service_tables,environment,simulate,run,BASE,SWITCH

class SimulatorTests(unittest.TestCase):
    def test_distribution(self):
        cdf,mean=service_tables()
        self.assertTrue(np.all(np.diff(cdf,axis=1)>=0))
        np.testing.assert_allclose(cdf[:,-1],1)
        np.testing.assert_allclose(cdf[:,0],(1-np.linspace(.4,.9,501))/(1-np.linspace(.4,.9,501)**10))
        self.assertTrue(np.all(np.diff(mean)>0))
    def test_regimes(self):
        lam,idx=environment('switch',20,10)
        self.assertEqual(lam,.15)
        np.testing.assert_allclose(idx[9]/1000+.4,BASE)
        np.testing.assert_allclose(idx[10]/1000+.4,SWITCH)
    def test_no_arrivals(self):
        cdf,means=service_tables();h=8
        q,d,a,c,aa,cc,*extra=simulate(np.zeros((h,1),dtype=np.bool_),np.zeros((h,1)),np.array([0]),np.zeros((h,1,1),np.int16),cdf,means,.999,.01)
        self.assertEqual(q.sum()+d.sum()+a+c+aa+cc,0)
    def test_nonpreemptive_two_slot(self):
        h=6;arr=np.zeros((h,1),dtype=np.bool_);arr[3,0]=True
        cdf=np.array([[0.,1.]])
        q,d,a,c,aa,cc,*extra=simulate(arr,np.zeros((h,1)),np.array([0]),np.zeros((h,1,1),np.int16),cdf,np.array([2.]),.999,.01)
        # searchsorted right selects service time 2; arrival at 3 completes end of 4.
        np.testing.assert_array_equal(q,[0,0,0,0,1,0]);np.testing.assert_array_equal(d,[2]);self.assertEqual((a,c,aa,cc),(1,1,1,1))
    def test_seed_reproducibility(self):
        x=run('switch',1000,19,.999);y=run('switch',1000,19,.999)
        for a,b in zip(x,y):np.testing.assert_array_equal(a,b)
    def test_conservation(self):
        q,d,a,c,aa,cc,*extra=run('switch',2000,20,1.)
        self.assertTrue(np.all(q>=0));self.assertEqual(cc,aa);self.assertEqual(d.size,c);self.assertEqual(c,a)

    def test_drain_last_arrival(self):
        h=4;arr=np.zeros((h,1),dtype=np.bool_);arr[-1,0]=True
        q,d,a,c,aa,cc,e,m,drain,final=simulate(arr,np.zeros((h,1)),np.array([0]),np.zeros((h,1,1),np.int16),np.array([[0.,1.]]),np.array([2.]),.999,.01)
        np.testing.assert_array_equal(d,[2]);self.assertEqual((a,c,aa,cc,drain,final),(1,1,1,1,1,1))
        self.assertTrue(np.isnan(e[0,0,0]))
    def test_estimator_exact(self):
        h=201;arr=np.ones((h,1),dtype=np.bool_)
        q,d,a,c,aa,cc,e,m,drain,final=simulate(arr,np.zeros((h,1)),np.array([0]),np.zeros((h,1,1),np.int16),np.array([[0.,1.]]),np.array([2.]),.999,.01)
        np.testing.assert_allclose(e[1:,0,0],0,atol=1e-6);self.assertTrue(np.all(m[1:]>0))
    def test_load(self):
        from simulator import worst_capacity
        for name in ('isolated','contention'):
            cap=worst_capacity(name)
            self.assertAlmostEqual(environment(name,100,50,.95)[0]/cap,.95)

    def test_local_swap_only_server_zero(self):
        _,idx=environment('local_swap',60,30)
        base=np.rint((BASE-.4)*1000).astype(np.int16)
        swapped=base.copy();swapped[:,0]=np.rint((SWITCH[:,0]-.4)*1000)
        np.testing.assert_array_equal(idx[:20],np.broadcast_to(base,(20,10,10)))
        np.testing.assert_array_equal(idx[20:40],np.broadcast_to(swapped,(20,10,10)))
        np.testing.assert_array_equal(idx[40:],np.broadcast_to(base,(20,10,10)))
        self.assertLess(base[0,0],base[1,0]);self.assertGreater(swapped[0,0],swapped[1,0])
    def test_local_swap_capacity(self):
        from simulator import static_capacity,worst_capacity
        swapped=BASE.copy();swapped[:,0]=SWITCH[:,0]
        cap=min(static_capacity(BASE),static_capacity(swapped))
        self.assertAlmostEqual(worst_capacity('local_swap'),cap)
        for rho in (.7,.85,.95):self.assertAlmostEqual(environment('local_swap',60,30,rho)[0],rho*cap)
    def test_gradual_capacity(self):
        from simulator import gradual_capacity,static_capacity
        h=60;_,idx=environment('gradual',h,h//2);cap=min(static_capacity(.4+r/1000) for r in idx)
        self.assertAlmostEqual(gradual_capacity(h),cap)
        self.assertAlmostEqual(environment('gradual',h,h//2,.95)[0],.95*cap)

if __name__=='__main__':unittest.main()
