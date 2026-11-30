import warnings

import torch

from .spline import B_batch


class KFAC:
    '''
    Kronecker-factored approximate curvature (K-FAC) optimizer for KANs.

    A KAN layer is a linear layer applied to a feature vector. For each input
    x_i, the features are [base_fun(x_i), B_0(x_i), ..., B_{G+k-1}(x_i)], and
    output j is

        y_j = sum_i mask_ij * (scale_base_ij * base_fun(x_i)
                               + scale_sp_ij * sum_b coef_ijb * B_b(x_i)).

    Writing W_eff[j, (i, 0)] = mask_ij * scale_base_ij and
    W_eff[j, (i, 1 + b)] = mask_ij * scale_sp_ij * coef_ijb, the layer is
    y = W_eff a(x). The Gauss-Newton block of W_eff is therefore approximated
    by S (x) A, with A = E[a a^T] (input factor) and S = E[g g^T] (output
    factor, g = d output / d y). K-FAC preconditions the gradient with the
    damped inverse of S (x) A, maps the step back to ``coef`` and
    ``scale_base`` (``scale_sp`` is kept fixed during the step, since
    scale_sp * coef is redundant), and chooses the step length and momentum
    by minimizing the damped Gauss-Newton quadratic model, as in
    Martens & Grosse (2015). The damping lambda is adapted with the
    Levenberg-Marquardt rule.

    Assumptions: mean squared error loss, no regularization term, and no
    trainable parameters outside the KAN layers (the symbolic branch is
    disabled during ``fit`` unless symbolic functions are active; affine
    node parameters are not trainable by default). Parameters outside the
    KAN layers are left unchanged.

    Args:
    -----
        model : MultKAN
        lam : float
            initial damping. Default: 1e-2.
        lam_min, lam_max : float
            bounds for the damping.
        momentum : bool
            if True, combine the new direction with the previous step.
        max_tries : int
            number of damping increases tried when a step increases the loss.

    Example
    -------
    >>> from kan import *
    >>> model = KAN(width=[2,5,1], grid=5, k=3, seed=0)
    >>> f = lambda x: torch.exp(torch.sin(torch.pi*x[:,[0]]) + x[:,[1]]**2)
    >>> dataset = create_dataset(f, n_var=2)
    >>> model.fit(dataset, opt='KFAC', steps=50);
    '''

    def __init__(self, model, lam=1e-2, lam_min=1e-8, lam_max=1e8, momentum=True, max_tries=6):
        self.model = model
        self.lam = lam
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.momentum = momentum
        self.max_tries = max_tries
        self.layers = list(model.act_fun)
        self.prev = None
        self._warned = False

    def reset(self):
        '''
        forget the previous step (call after the grid or the parameters are changed outside the optimizer)
        '''
        self.prev = None

    # ------------------------------------------------------------------ utils
    def _params(self):
        '''
        parameters updated by K-FAC: (layer index, name, tensor)
        '''
        out = []
        for l, layer in enumerate(self.layers):
            if layer.coef.requires_grad:
                out.append((l, 'coef', layer.coef))
            if layer.scale_base.requires_grad:
                out.append((l, 'scale_base', layer.scale_base))
        return out

    def _warn_unsupported(self):
        if self._warned:
            return
        self._warned = True
        kan_ids = {id(layer.coef) for layer in self.layers} | {id(layer.scale_base) for layer in self.layers} | {id(layer.scale_sp) for layer in self.layers}
        others = [n for n, p in self.model.named_parameters() if p.requires_grad and id(p) not in kan_ids]
        if getattr(self.model, 'symbolic_enabled', False) or getattr(self.model, 'affine_trainable', False):
            warnings.warn('KFAC only updates the spline coefficients and base scales of the KAN layers; '
                          'symbolic and affine parameters are left unchanged (%d tensors).' % len(others))

    def _forward_capture(self, x):
        xs, ys = [], []

        def hook(module, inputs, output):
            xs.append(inputs[0].detach())
            ys.append(output[0])

        handles = [layer.register_forward_hook(hook) for layer in self.layers]
        try:
            out = self.model(x)
        finally:
            for h in handles:
                h.remove()
        return out, xs, ys

    @staticmethod
    def _features(layer, x):
        '''
        a(x): (batch, in_dim * (G + k + 1)), [base_fun, B_0, ..., B_{G+k-1}] for each input
        '''
        b = B_batch(x, layer.grid, k=layer.k)
        a = torch.cat([layer.base_fun(x)[:, :, None], b], dim=2)
        return a.reshape(x.shape[0], -1)

    def _Jv(self, x, params, dirs):
        '''
        Jacobian-vector products of the model output, J d for each direction d (double-backward trick)
        '''
        out = self.model(x)
        u = torch.zeros_like(out, requires_grad=True)
        g = torch.autograd.grad(out, params, grad_outputs=u, create_graph=True, allow_unused=True)
        res = []
        for d in dirs:
            s = sum((gi * di).sum() for gi, di in zip(g, d) if gi is not None)
            res.append(torch.autograd.grad(s, u, retain_graph=True)[0].detach())
        return res

    def _loss(self, x, y):
        with torch.no_grad():
            return torch.mean((self.model(x) - y) ** 2)

    # ------------------------------------------------------------------- step
    def step(self, x, y):
        '''
        one K-FAC step on the batch (x, y). Returns the training loss after the step.
        '''
        self._warn_unsupported()
        model = self.model
        plist = self._params()
        params = [p for _, _, p in plist]

        # forward with captured layer inputs and outputs
        out, xs, ys = self._forward_capture(x)
        n, n_out = out.shape
        loss = torch.mean((out - y) ** 2)
        grads = torch.autograd.grad(loss, params + ys, retain_graph=True, allow_unused=True)
        g_theta = [gr if gr is not None else torch.zeros_like(p) for gr, p in zip(grads[:len(params)], params)]
        dl_dy = grads[len(params):]

        # output sensitivities g = d out / d y_l, one backward pass per network output
        S = [0.] * len(self.layers)
        for k in range(n_out):
            v = torch.zeros_like(out)
            v[:, k] = 1.
            gk = torch.autograd.grad(out, ys, grad_outputs=v, retain_graph=True, allow_unused=True)
            for l, gl in enumerate(gk):
                if gl is not None:
                    gl = gl.detach().double()
                    S[l] = S[l] + gl.T @ gl / n

        # per-layer factors and their eigendecompositions
        fac = []
        for l, layer in enumerate(self.layers):
            a = self._features(layer, xs[l]).double()
            A = a.T @ a / n
            Sl = S[l] if torch.is_tensor(S[l]) else torch.zeros(layer.out_dim, layer.out_dim, dtype=torch.float64, device=a.device)
            G = dl_dy[l].detach().double().T @ a if dl_dy[l] is not None else torch.zeros(layer.out_dim, a.shape[1], dtype=torch.float64, device=a.device)
            ea, qa = torch.linalg.eigh(A)
            es, qs = torch.linalg.eigh(Sl)
            pi2 = (torch.trace(A) / A.shape[0]) / (torch.trace(Sl) / Sl.shape[0] + 1e-30)
            fac.append(dict(ea=ea.clamp_min(0), qa=qa, es=es.clamp_min(0), qs=qs, G=G, pi=torch.sqrt(pi2.clamp_min(1e-30))))

        loss0 = loss.detach()
        m = n * n_out
        for _ in range(self.max_tries):
            delta = self._direction(fac, plist)
            dirs = [delta] if (self.prev is None or not self.momentum) else [delta, self.prev]
            Jd = self._Jv(x, params, dirs)
            d, pred = self._combine(dirs, Jd, g_theta, m)
            with torch.no_grad():
                for p, di in zip(params, d):
                    p.add_(di)
            loss1 = self._loss(x, y)
            if torch.isfinite(loss1) and loss1 < loss0:
                rho = ((loss1 - loss0) / (pred - 1e-30)).item()
                if rho > 0.75:
                    self.lam = max(self.lam * 2 / 3, self.lam_min)
                elif rho < 0.25:
                    self.lam = min(self.lam * 1.5, self.lam_max)
                self.prev = [di.detach().clone() for di in d]
                return loss1
            with torch.no_grad():
                for p, di in zip(params, d):
                    p.sub_(di)
            self.lam = min(self.lam * 4, self.lam_max)
            self.prev = None
        return loss0

    def _direction(self, fac, plist):
        '''
        preconditioned direction -(S + g_S I)^-1 G (A + g_A I)^-1 for each layer, mapped to (coef, scale_base)
        '''
        out = []
        sq = self.lam ** 0.5
        for l, layer in enumerate(self.layers):
            f = fac[l]
            g_a, g_s = f['pi'] * sq, sq / f['pi']
            t = f['qs'].T @ f['G'] @ f['qa']
            t = t / ((f['es'] + g_s)[:, None] * (f['ea'] + g_a)[None, :])
            dw = -(f['qs'] @ t @ f['qa'].T)                          # (out, in * F)
            F = layer.coef.shape[2] + 1
            dw = dw.reshape(layer.out_dim, layer.in_dim, F).permute(1, 0, 2).to(layer.coef.dtype)
            mask = layer.mask.data
            sp = layer.scale_sp.data * mask
            safe = torch.where(sp.abs() > 1e-12, sp, torch.ones_like(sp))
            d_coef = torch.where((sp.abs() > 1e-12)[:, :, None], dw[:, :, 1:] / safe[:, :, None], torch.zeros_like(dw[:, :, 1:]))
            d_sb = dw[:, :, 0] * mask
            for (ll, name, p) in plist:
                if ll != l:
                    continue
                out.append(d_coef if name == 'coef' else d_sb)
        return out

    def _combine(self, dirs, Jd, g_theta, m):
        '''
        choose (alpha, mu) minimizing the damped Gauss-Newton quadratic model; returns the step and the undamped predicted change
        '''
        lam = self.lam
        k = len(dirs)
        H = torch.zeros(k, k, dtype=torch.float64)
        b = torch.zeros(k, dtype=torch.float64)
        for i in range(k):
            b[i] = sum((g * d).sum() for g, d in zip(g_theta, dirs[i])).double()
            for j in range(k):
                gn = 2.0 / m * (Jd[i] * Jd[j]).sum().double()
                damp = lam * sum((di * dj).sum() for di, dj in zip(dirs[i], dirs[j])).double()
                H[i, j] = gn + damp
        try:
            coefs = torch.linalg.solve(H, -b)
        except RuntimeError:
            coefs = torch.zeros(k, dtype=torch.float64)
            coefs[0] = -b[0] / H[0, 0]
        if not torch.all(torch.isfinite(coefs)):
            coefs = torch.zeros(k, dtype=torch.float64)
            coefs[0] = -b[0] / H[0, 0]
        d = [sum(coefs[i].item() * dirs[i][t] for i in range(k)) for t in range(len(dirs[0]))]
        Jd_comb = sum(coefs[i].item() * Jd[i] for i in range(k))
        pred = sum((g * di).sum() for g, di in zip(g_theta, d)) + 0.5 * 2.0 / m * (Jd_comb ** 2).sum()
        return d, pred.detach()
