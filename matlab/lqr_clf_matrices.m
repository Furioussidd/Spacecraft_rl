function [K,P,S] = lqr_clf_matrices(Q,R,c)
%LQR_CLF_MATRICES LQR gain, then the separate Lyapunov matrix used for CLF.
% Uses toolbox functions when present; otherwise solves the same equations.
A = c.A; B = c.B;
D = diag(c.state_scale);
us = c.thrust_n/c.initial_mass_kg;
Qn = D'*Q*D;

if exist('lqr','file') == 2
    [K,S] = lqr(A,B,Q,R);
else
    % Normalize units and time before the Hamiltonian/Schur CARE solve.
    ts = 1/c.mean_motion;
    An = ts*(D\A*D);
    Bn = ts*(D\B)*us;
    Rn = R*us^2;
    H = [An, -Bn*(Rn\Bn'); -Qn, -An'];
    [U,T] = schur(H,'real');
    assert(sum(real(ordeig(T)) < 0) == 6, 'CARE stable subspace is not separated.');
    [U,~] = ordschur(U,T,'lhp');
    assert(rcond(U(1:6,1:6)) > 1e-12, 'CARE subspace is ill-conditioned.');
    Sn = real(U(7:12,1:6)/U(1:6,1:6));
    Sn = (Sn+Sn')/2;
    S = D'\(ts*Sn)/D;
    K = R\(B'*S);
end

Ac = A-B*K;
assert(all(real(eig(Ac)) < 0), 'The unsaturated LQR closed loop is not stable.');
if exist('lyap','file') == 2
    P = lyap(Ac',Q); % Ac'*P + P*Ac = -Q
else
    Acn = D\Ac*D;
    L = kron(eye(6),Acn') + kron(Acn',eye(6));
    Pn = reshape(-L\Qn(:),6,6);
    P = D'\Pn/D;
end
P = (P+P')/2;

% Reject a bad numerical solve instead of silently applying its controller.
care = A'*S+S*A-S*B*(R\B')*S+Q;
lyapunov = Ac'*P+P*Ac+Q;
assert(norm(D'*care*D,'fro')/norm(Qn,'fro') < 1e-6, 'Large CARE residual.');
assert(norm(D'*lyapunov*D,'fro')/norm(Qn,'fro') < 1e-7, 'Large Lyapunov residual.');
assert(all(eig(D'*P*D) > 0), 'P is not positive definite.');
end
