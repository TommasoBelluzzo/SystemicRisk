% Classifies existing PSY episodes without changing their boundaries.
%
% [INPUT]
% p = A vector of prices.
% boundaries = A k-by-2 matrix of original episode start and end indices.
%
% [OUTPUT]
% detection = A logical t-by-6 matrix (BUB, BMPH, BRPH, NBUB, BOM, COL).
% BMPH and BRPH flag all accepted appreciation and depreciation phases, respectively.
% breakdown = A double k-by-4 matrix (start, turning point, end, classification).
% Classification codes: 0 = discard, 1 = bubble, 2 = negative bubble,
%   3 = boom, 4 = collapse. The turning point belongs to the first phase.

function [detection,breakdown] = psy_classification(p,boundaries)

    p = double(p(:));
    t = numel(p);
    validateattributes(boundaries,{'numeric'},{'real','2d','ncols',2,'finite','integer','positive','<=',t});

    if (any(boundaries(:,1) > boundaries(:,2)) || any(boundaries(2:end,1) <= boundaries(1:end-1,2)))
        error('SystemicRisk:InvalidPSYEpisodes','Invalid or overlapping PSY episode boundaries.');
    end

    k = size(boundaries,1);
    detection = false(t,6);
    breakdown = [double(boundaries(:,1)) NaN(k,1) double(boundaries(:,2)) zeros(k,1)];
    labels = ["bubble" "negative_bubble" "boom" "collapse"];

    for i = 1:k
        a = boundaries(i,1);
        b = boundaries(i,2);
        history = p(max(1,a-253):a-1);
        episode = p(a:b);

        if (numel(history) < 3 || any(~isfinite(history) | history <= 0) || any(~isfinite(episode) | episode <= 0))
            continue;
        end

        sigma = std(diff(log(history)));
        [classification,diagnostics] = classify_explosive_episodes(episode,sigma,"multiscale",0.30,0.10);
        code = find(labels == classification,1);

        if (isempty(code))
            continue;
        end

        breakdown(i,4) = code;

        if (code <= 2)
            turning_point = a + diagnostics.TurningPoints(1) - 1;
            breakdown(i,2) = turning_point;
        end

        switch (code)
            case 1
                detection(a:b,1) = true;
                detection(a:turning_point,2) = true;
                detection(turning_point+1:b,3) = true;
            case 2
                detection(a:b,4) = true;
                detection(a:turning_point,3) = true;
                detection(turning_point+1:b,2) = true;
            case 3
                detection(a:b,5) = true;
                detection(a:b,2) = true;
            case 4
                detection(a:b,6) = true;
                detection(a:b,3) = true;
        end
    end

end

function [classification,diagnostics] = classify_explosive_episodes(p,sigma,mode,minimum_persistence,minimum_reversal)

    validateattributes(p,{'numeric'},{'real','vector','nonempty','finite','positive'});
    validateattributes(sigma,{'numeric'},{'real','scalar','finite','nonnegative'});

    p = double(p(:));
    sigma = double(sigma);
    n = numel(p);
    z = log(p ./ p(1));

    minimum_up = max(log(1.06),4 * sigma);
    minimum_down = max(-log(0.94),4 * sigma);
    if (nargin < 3)
        mode = "multiscale";
    end

    if (nargin < 4)
        minimum_persistence = 0.30;
    end

    if (nargin < 5)
        minimum_reversal = 0.10;
    end

    validateattributes(minimum_reversal,{'numeric'},{'real','scalar','finite','nonnegative'});

    mode = validatestring(mode,{'daily','duration','multiscale'});
    validateattributes(minimum_persistence,{'numeric'},{'real','scalar','finite','>=',0,'<=',1});

    classification = "discard";
    diagnostics = struct('TurningPoints',zeros(0,1),'Reason',"no_coherent_structure", ...
        'PhaseReturns',zeros(0,1),'PhasePersistence',zeros(0,1),'PhaseValid',false(0,1));

    [~,peak] = max(z);
    [~,trough] = min(z);
    turning_points = [peak trough];
    directions = [1 -1];
    labels = ["bubble" "negative_bubble"];
    accepted = false(1,2);
    returns = zeros(2,2);
    persistence = zeros(2,2);

    for i = 1:2
        k = turning_points(i);

        if (k <= 1 || k >= n)
            continue;
        end

        [returns(1,i),persistence(1,i),valid_first] = evaluate_phase(z,1,k,directions(i),minimum_up,minimum_down,minimum_persistence,mode);
        [returns(2,i),persistence(2,i),valid_second] = evaluate_phase(z,k,n,-directions(i),minimum_up,minimum_down,minimum_persistence,mode);
        if (valid_first && valid_second)
            reversal = abs(p(end) - p(k)) / abs(p(k) - p(1));
            accepted(i) = (reversal >= (minimum_reversal - 1e-12));
        end
    end

    if (all(accepted))
        diagnostics.Reason = "competing_reversals";
        return;
    end

    if (any(accepted))
        i = find(accepted,1);
        classification = labels(i);
        diagnostics.TurningPoints = turning_points(i);
        diagnostics.Reason = "accepted";
        diagnostics.PhaseReturns = returns(:,i);
        diagnostics.PhasePersistence = persistence(:,i);
        diagnostics.PhaseValid = true(2,1);
        return;
    end

    labels = ["boom" "collapse"];

    for i = 1:2
        [phase_return,phase_persistence,valid] = evaluate_phase(z,1,n,directions(i),minimum_up,minimum_down,minimum_persistence,mode);

        if (valid)
            classification = labels(i);
            diagnostics.Reason = "accepted";
            diagnostics.PhaseReturns = phase_return;
            diagnostics.PhasePersistence = phase_persistence;
            diagnostics.PhaseValid = true;
            return;
        end
    end

end

function [phase_return,persistence,valid] = evaluate_phase(z,a,b,direction,minimum_up,minimum_down,minimum_persistence,mode)

    net = z(b) - z(a);
    changes = diff(z(a:b));
    variation = sum(abs(changes));
    largest = max([0; direction * changes]);
    persistence = 0;

    if (variation > 0)
        persistence = ((direction * net) - largest) / variation;
    end

    m = numel(changes);

    if (strcmp(mode,'duration'))
        persistence = persistence * sqrt(max(1,m / 20));
    elseif (strcmp(mode,'multiscale') && m >= 20)
        numerator = (direction * net) - largest;
        x = z(a:b);

        for k = [2 5 10 20 40 60]
            if (k > floor(m / 5))
                continue;
            end

            coarse_variation = (sum(abs(x(2:k) - x(1))) + ...
                sum(abs(x(k+1:end) - x(1:end-k))) + ...
                sum(abs(x(end) - x(end-k+1:end-1)))) / k;

            if (coarse_variation > 0)
                persistence = max(persistence,numerator / coarse_variation);
            end
        end
    end

    if (direction == 1)
        minimum_magnitude = minimum_up;
    else
        minimum_magnitude = minimum_down;
    end

    phase_return = expm1(net);
    valid = (direction * net >= minimum_magnitude && persistence >= minimum_persistence);

end