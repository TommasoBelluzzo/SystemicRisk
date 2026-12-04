% Returns the applicable comparison scoring methods and their configured weights.
%
% [INPUT]
% dataset = The canonical dataset.
% settings = The comparison configuration section.
% indices = The retained observation indices.
%
% [OUTPUT]
% methods = The active scoring method identifiers.
% weights = The corresponding score weights.
% dummy = The retained crisis indicator, or [] when no binary target is available.

function [methods,weights,dummy] = get_comparison_methods(dataset,settings,indices)

    methods = ["GC","LM","PPS","PD"];
    weights = [settings.GrangerWeight settings.LogisticWeight settings.PredictivePowerWeight settings.PriceDiscoveryWeight];
    dummy = [];

    if (isfield(dataset,'Crises'))
        dates = dataset.Dates(indices);
        crises = dataset.Crises;
        dummy = zeros(numel(indices),1);

        for i = 1:numel(crises.StartDates)
            dummy(dates >= crises.StartDates(i) & dates <= crises.EndDates(i)) = 1;
        end

        if (numel(unique(dummy)) < 2)
            dummy = [];
        end
    end

    active = weights > 0;

    if (isempty(dummy))
        active(2:3) = false;
    end

    methods = methods(active);
    weights = weights(active);

end
