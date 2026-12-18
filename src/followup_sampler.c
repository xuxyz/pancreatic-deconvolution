// Five-type allocation Gibbs kernel. Genes with zero observed counts have
// deterministic zero allocations. Their Dirichlet mass is one residual bin.
// Build via python src/followup_models.py. NumPy supplies the random generators.
#include <numpy/random/distributions.h>

void sample_allocations(bitgen_t *state, int g, const int64_t *y, const double *a,
                        const double *rest, int burn, int n, double *saved) {
    double weight[g*5], theta[5], sum[5];
    binomial_t bin = {0};
    for (int j=0;j<5;j++) {
        double initial = random_standard_exponential(state);
        for (int i=0;i<g;i++) weight[5*i+j]=a[5*i+j]*initial;
    }
    for (int it=-burn;it<n;it++) {
        int totals[5]={0};
        for (int j=0;j<5;j++) sum[j]=rest[j]>0?random_standard_gamma(state,rest[j]):0;
        for (int i=0;i<g;i++) {
            double *w=weight+5*i;
            double tail[5];
            tail[4]=w[4];
            for (int j=3;j>=0;j--) tail[j]=tail[j+1]+w[j];
            int left=y[i];
            for (int j=0;j<5;j++) {
                int x=0;
                if(left>0 && w[j]>0)
                    x=(j==4 || tail[j]==w[j])?left:random_binomial(state,w[j]/tail[j],left,&bin);
                totals[j]+=x;
                left-=x;
                w[j]=random_standard_gamma(state,a[i*5+j]+x);
                sum[j]+=w[j];
            }
            if (left>0) { saved[0]=NAN; return; }
        }
        double norm=0;
        for (int j=0;j<5;j++) {
            theta[j]=random_standard_gamma(state,1.+totals[j]);
            norm+=theta[j];
        }
        for (int j=0;j<5;j++) {
            if(it>=0) saved[5*it+j]=theta[j]/norm;
            theta[j]/=sum[j];
        }
        for(int i=0;i<g;i++)
            for(int j=0;j<5;j++) weight[5*i+j]*=theta[j];
    }
}
