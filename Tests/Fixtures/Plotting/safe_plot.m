% Substitutes figure persistence only in numerical integration tests.
% This directory must never be added to the production path.

function [saved,failed] = safe_plot(handle,analysis_directory)

    assert(startsWith(func2str(handle),'@(id)draw_analysis_fixture('),'SystemicRisk:UnexpectedPlotFixture','Only the default analyzer fixture may bypass figure persistence.');
    assert(isfolder(analysis_directory), ...
        'SystemicRisk:UnexpectedPlotFixture','The analysis destination is invalid.');

    saved = 1;
    failed = 0;

end
