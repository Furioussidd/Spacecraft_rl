function [A,B] = cwh_matrices(n)
%CWH_MATRICES x = [position(3); velocity(3)], input u = acceleration(3).
A = zeros(6);
A(1:3,4:6) = eye(3);
A(4,1) = 3*n^2;
A(4,5) = 2*n;
A(5,4) = -2*n;
A(6,3) = -n^2;
B = [zeros(3); eye(3)];
end
