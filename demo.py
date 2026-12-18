import pandas as pd
import numpy as np

def sample():
    g=np.random.default_rng(23)
    plan=g.choice(['Premium','Basic','Standard'],600)
    failed=g.integers(0,3,600)
    left=g.random(600)<(.04+.34*(plan=='Basic')+.11*failed)
    return pd.DataFrame({'customer_id':range(600),'plan':plan,'monthly_fee':g.uniform(5,25,600),
        'failed_payments':failed,'watch_hours':g.integers(0,120,600),'churn':left.astype(int),
        'cancellation_reason':np.where(left,np.where(failed>0,'Payment failure','Price'),None)})

