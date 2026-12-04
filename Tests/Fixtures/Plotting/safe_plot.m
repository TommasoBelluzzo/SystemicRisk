% Substitutes figure persistence only in numerical integration tests.
% This directory must never be added to the production path.

function [saved,failed] = safe_plot(handle,analysis_directory,identifier,plot_index)

    assert(isequal(handle,@draw_analysis_fixture),'SystemicRisk:UnexpectedPlotFixture','Only the default analyzer fixture may bypass figure persistence.');
    assert(isfolder(analysis_directory) && strlength(identifier) > 0 && plot_index == 1, ...
        'SystemicRisk:UnexpectedPlotFixture','The analysis destination or plot index is invalid.');

    saved = 1;
    failed = 0;

end
