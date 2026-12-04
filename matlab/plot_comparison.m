function plot_comparison(results,labels,c,destination)
%PLOT_COMPARISON Nominal-case histories; summary.csv covers all test cases.
visibility = 'off';
if usejava('desktop'), visibility = 'on'; end
fig = figure('Color','w','Visible',visibility,'Position',[80 80 1100 760]);
layout = tiledlayout(fig,2,2,'TileSpacing','compact');
palette = [0.00 0.35 0.70; 0.85 0.33 0.10; 0.10 0.55 0.20; 0.55 0.20 0.70];
ax = gobjects(4,1);
for k = 1:4
    ax(k) = nexttile(layout);
    hold(ax(k),'on'); grid(ax(k),'on');
    set(ax(k),'Color','w','XColor',[.1 .1 .1],'YColor',[.1 .1 .1], ...
        'GridColor',[.6 .6 .6],'GridAlpha',.3,'MinorGridAlpha',.15,'FontSize',11);
end
for k = 1:numel(results)
    r = results{k};
    t = r.time_s/c.orbit_period_s;
    style = '-';
    if k > 2, style = '--'; end
    color = palette(mod(k-1,size(palette,1))+1,:);
    args = {'LineWidth',1.5,'Color',color,'LineStyle',style};
    plot(ax(1),r.state(:,1),r.state(:,2),args{:});
    plot(ax(2),t,max(vecnorm(r.state(:,1:3),2,2),1e-12),args{:});
    plot(ax(3),t,max(vecnorm(r.state(:,4:6),2,2),1e-12),args{:});
    plot(ax(4),t,r.state(:,8),args{:});
end
plot(ax(1),0,0,'kx','HandleVisibility','off');
set(ax(2:3),'YScale','log');
yline(ax(2),c.position_tolerance_m,'--','Color',[.5 .5 .5],'HandleVisibility','off');
yline(ax(3),c.velocity_tolerance_m_s,'--','Color',[.5 .5 .5],'HandleVisibility','off');
title(ax(1),'Relative trajectory'); xlabel(ax(1),'x (m)'); ylabel(ax(1),'y (m)');
title(ax(2),'Position error'); xlabel(ax(2),'Time (revolutions)'); ylabel(ax(2),'Distance (m)');
title(ax(3),'Relative speed'); xlabel(ax(3),'Time (revolutions)'); ylabel(ax(3),'Speed (m/s)');
title(ax(4),'Control effort'); xlabel(ax(4),'Time (revolutions)'); ylabel(ax(4),'Delta-v (m/s)');
legend(ax(1),labels,'Location','best','Color','w','TextColor',[.1 .1 .1],'Interpreter','none');
title(layout,'Nominal case: same spacecraft model and initial state','Color',[.1 .1 .1]);
set(findall(fig,'Type','text'),'Color',[.1 .1 .1]);
exportgraphics(fig,destination,'Resolution',150);
if strcmp(visibility,'off'), close(fig); end
end
