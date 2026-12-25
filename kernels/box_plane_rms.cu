// Fit a plane z = a*x + b*y + c to the depth pixels in each box; return RMS distance from it.
// One thread block per box; threads share the box's pixels, then reduce in shared memory.
extern "C" __global__ void box_plane_rms(const float* depth, const long long* offset, const int* width, const int* box, float* out, int n_boxes)
{
    int b = blockIdx.x;
    if (b >= n_boxes) return;
    const float* img = depth + offset[b];
    int W = width[b];
    int x1 = box[4*b], y1 = box[4*b+1], x2 = box[4*b+2], y2 = box[4*b+3];
    int bw = x2 - x1, total = bw * (y2 - y1);
    double cx = 0.5 * (x1 + x2), cy = 0.5 * (y1 + y2);

    __shared__ double sh[256][9];
    int t = threadIdx.x;
    double s[9] = {0,0,0,0,0,0,0,0,0};   // n x y z xx xy yy xz yz
    for (int i = t; i < total; i += blockDim.x) {
        int u = x1 + i % bw, v = y1 + i / bw;
        double z = img[(long long)v * W + u];
        if (!(z > 0.0 && z < 1e9)) continue;
        double x = u - cx, y = v - cy;
        s[0] += 1; s[1] += x; s[2] += y; s[3] += z;
        s[4] += x*x; s[5] += x*y; s[6] += y*y; s[7] += x*z; s[8] += y*z;
    }
    for (int k = 0; k < 9; ++k) sh[t][k] = s[k];
    __syncthreads();
    for (int k = 0; k < 9; ++k) { s[k] = 0; for (int j = 0; j < (int)blockDim.x; ++j) s[k] += sh[j][k]; }

    // Solve the 3x3 normal equations (every thread gets the same answer)
    double n = s[0];
    double mx = s[1]/n, my = s[2]/n, mz = s[3]/n;
    double cxx = s[4] - n*mx*mx, cxy = s[5] - n*mx*my, cyy = s[6] - n*my*my;
    double cxz = s[7] - n*mx*mz, cyz = s[8] - n*my*mz;
    double det = cxx*cyy - cxy*cxy;
    bool ok = n >= 3 && det > 1e-9;
    double a = ok ? (cxz*cyy - cyz*cxy) / det : 0.0;
    double c = ok ? (cyz*cxx - cxz*cxy) / det : 0.0;
    __syncthreads();   // all threads finished reading sh

    double e = 0;
    for (int i = t; i < total; i += blockDim.x) {
        int u = x1 + i % bw, v = y1 + i / bw;
        double z = img[(long long)v * W + u];
        if (!(z > 0.0 && z < 1e9)) continue;
        double r = (z - mz) - a*((u - cx) - mx) - c*((v - cy) - my);
        e += r*r;
    }
    sh[t][0] = e;
    __syncthreads();
    if (t == 0) {
        double sum = 0;
        for (int j = 0; j < (int)blockDim.x; ++j) sum += sh[j][0];
        out[b] = ok ? (float)sqrt(sum / n) : -1.0f;
    }
}
