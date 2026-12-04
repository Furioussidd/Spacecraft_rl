function dy = spacecraft_dynamics(y,u,c)
%SPACECRAFT_DYNAMICS Relative motion, actual-thrust mass loss, and delta-v.
mass = max(y(7),c.minimum_mass_kg);
dy = [c.A*y(1:6)+c.B*u; ...
    -mass*norm(u)/(c.isp_s*c.g0_m_s2); norm(u)];
end
