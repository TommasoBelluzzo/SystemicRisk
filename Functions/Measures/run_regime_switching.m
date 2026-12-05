% Executes Regime Switching Measures using the canonical dataset and configuration.
%
% [INPUT]
% dataset = A canonical dataset returned by load_dataset.
% configuration = A canonical configuration returned by load_configuration.
% pool = The process-based parallel pool, or [] in serial mode.
%
% [OUTPUT]
% result = A structure containing intermediate and final Regime Switching calculations.
% stopped = A boolean indicating whether execution was cancelled.
%
% [NOTES]
% Each independent task fits one selected state count to one firm's pre-default sample.
% Rows of the result cell arrays and columns of the aggregate indicators follow StateCounts.
% Execution metadata is assigned centrally.

function [result,stopped] = run_regime_switching(dataset,configuration,pool)

    arguments
        dataset
        configuration
        pool
    end

    settings = configuration.Measures.RegimeSwitching;
    execution = configuration.Execution;
    [ds,task_arguments] = prepare_execution(dataset,settings);

    result = [];
    [bar,cleanup_bar] = open_family_progress(execution.ShowProgress,'Calculating regime-switching measures...'); %#ok<ASGLU>
    [task_results,stopped] = execute_family_tasks(@compute_task,task_arguments,execution.Mode,pool,bar,[0 1]);

    if (stopped)
        return;
    end

    stopped = update_family_progress(bar,1,'Finalizing regime-switching measures...');

    if (stopped)
        return;
    end

    assembled = finalize(ds,task_results);
    stopped = update_family_progress(bar);

    if (stopped)
        return;
    end

    result = assembled;

end

function [ds,task_arguments] = prepare_execution(dataset,settings)

    [t,n] = size(dataset.Returns);
    states = 2:4;
    states = states([settings.TwoStates settings.ThreeStates settings.FourStates]);

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    sample_lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    sample_lengths(present) = offsets(present) - 1;

    ds = struct();
    ds.T = t;
    ds.N = n;
    ds.StateCounts = states;
    ds.ObservationIndices = cell(n,1);
    task_arguments = cell(numel(states),n);

    for i = 1:n
        indices = (1:sample_lengths(i)).';
        r = dataset.Returns(indices,i);

        if (var(r) <= 0)
            error('SystemicRisk:InvalidRegimeSwitchingDataset','Firm %d requires a nonconstant pre-default sample.',i);
        end

        ds.ObservationIndices{i} = indices;

        for j = 1:numel(states)
            task_arguments{j,i} = {r,states(j)};
        end
    end

end

%% PROCESS

function task = compute_task(r,k)

    if (k == 2)
        [mu_params,s2_params,p,sprob,dur,cmu,cs2] = regime_switching_2(r);
    elseif (k == 3)
        [mu_params,s2_params,p,sprob,dur,cmu,cs2] = regime_switching_3(r);
    else
        [mu_params,s2_params,p,sprob,dur,cmu,cs2] = regime_switching_4(r);
    end

    task = struct();
    task.MeanParams = mu_params;
    task.VarianceParams = s2_params;
    task.TransitionMatrices = p;
    task.SmoothedProbabilities = sprob;
    task.Durations = dur;
    task.ConditionalMeans = cmu;
    task.ConditionalVariances = cs2;

end

function result = finalize(ds,results)

    n = ds.N;
    t = ds.T;
    m = numel(ds.StateCounts);

    result = struct();
    result.StateCounts = ds.StateCounts;
    result.MeanParams = cell(m,n);
    result.ConditionalMeans = cell(m,n);
    result.VarianceParams = cell(m,n);
    result.ConditionalVariances = cell(m,n);
    result.TransitionMatrices = cell(m,n);
    result.SmoothedProbabilities = cell(m,n);
    result.Durations = cell(m,n);
    result.AverageProbabilities = NaN(t,m);
    result.JointProbabilities = NaN(t,m);

    for i = 1:n
        offset = numel(ds.ObservationIndices{i});

        for j = 1:m
            task = results{j,i};
            k = ds.StateCounts(j);
            result.MeanParams{j,i} = task.MeanParams;
            result.ConditionalMeans{j,i} = [task.ConditionalMeans; NaN(t - offset,1)];
            result.VarianceParams{j,i} = task.VarianceParams;
            result.ConditionalVariances{j,i} = [task.ConditionalVariances; NaN(t - offset,1)];
            result.TransitionMatrices{j,i} = task.TransitionMatrices;
            result.SmoothedProbabilities{j,i} = [task.SmoothedProbabilities; NaN(t - offset,k)];
            result.Durations{j,i} = task.Durations;
        end
    end

    for j = 1:m
        k = ds.StateCounts(j);
        sprob = cell2mat(result.SmoothedProbabilities(j,:));
        sprob_hv = sprob(:,1:k:n*k);

        if (k == 4)
            sprob_hv = sprob_hv + sprob(:,2:k:n*k);
        end

        result.AverageProbabilities(:,j) = mean(sprob_hv,2,'omitnan');
        sprob_hv(isnan(sprob_hv)) = 1;
        result.JointProbabilities(:,j) = prod(sprob_hv,2);
    end

    result.ObservationIndices = ds.ObservationIndices;

end

%% INTERNAL CALCULATIONS

function [mu_params,s2_params,p,sprob,dur,cmu,cs2,e] = regime_switching_2(r)

    [indep_s_params,~,s2_params,p,sprob,dur,cmu,cs2,e] = regime_switching(r,[],[],2,true,@finit,[],[]);
    mu_params = indep_s_params{1};

    function [x0,ai,bi,ae,be,lb,ub] = finit(dep,~,~,~,~,~,~,options)

        tol = 2 * options.TolCon;

        dep_s2 = var(dep) .* [1.5; 0.5];
        dep_mu = [min(mean(dep(dep < 0)),-tol); max(mean(dep(dep > 0)),tol)];

        x0 = [dep_s2; dep_mu];
        lb = [zeros(2,1); -Inf(2,1)];
        ub = [Inf(2,1); Inf(2,1)];

        ai = [-1 1 0 0; 0 0 1 -1];
        bi = ones(2,1) .* -tol;
        ae = [];
        be = [];

    end

end

function [mu_params,s2_params,p,sprob,dur,cmu,cs2,e] = regime_switching_3(r)

    tmm = [NaN NaN 0; NaN NaN NaN; 0 NaN NaN];

    [indep_s_params,~,s2_params,p,sprob,dur,cmu,cs2,e] = regime_switching(r,[],[],3,true,@finit,tmm,[]);
    mu_params = indep_s_params{1};

    function [x0,ai,bi,ae,be,lb,ub] = finit(dep,~,~,~,~,~,~,options)

        tol = 2 * options.TolCon;

        dep_mu = [min(mean(dep(dep < 0)),-tol); mean(dep); max(mean(dep(dep > 0)),tol)];

        if ((dep_mu(2) <= dep_mu(1)) || (dep_mu(2) >= dep_mu(3)))
            dep_mu(2) = mean([dep_mu(1) dep_mu(3)]);
        end

        dep_s2 = var(dep) .* (1.5:-0.5:0.5).';

        x0 = [dep_s2; dep_mu];
        lb = [zeros(3,1); -Inf(2,1); tol];
        ub = [Inf(3,1); 0; Inf(2,1)];

        ai = [-1 1 0 0 0 0; 0 -1 1 0 0 0; 0 0 0 1 -1 0; 0 0 0 0 1 -1];
        bi = ones(4,1) .* -tol;
        ae = [];
        be = [];

    end

end

function [mu_params,s2_params,p,sprob,dur,cmu,cs2,e] = regime_switching_4(r)

    tmm = [NaN NaN 0 NaN; NaN NaN 0 0; 0 0 NaN NaN; NaN 0 NaN NaN];

    [indep_s_params,~,s2_params,p,sprob,dur,cmu,cs2,e] = regime_switching(r,[],[],4,true,@finit,tmm,[]);
    mu_params = indep_s_params{1};

    function [x0,ai,bi,ae,be,lb,ub] = finit(dep,~,~,~,~,~,p0,options)

        tol = 2 * options.TolCon;

        [v,d] = eig(p0,'vector');
        d_sorted = sort(abs(d),'descend');
        rho = d_sorted(1);
        v_indices = (abs(d - rho) < (rho * 4 * eps())).';

        uprob = abs(v(:,v_indices).');
        uprob = uprob ./ sum(uprob,2);

        up12 = uprob(1) + uprob(2);
        up1 = uprob(1) / up12;
        up2 = uprob(2) / up12;

        up34 = uprob(3) + uprob(4);
        up3 = uprob(3) / up34;
        up4 = uprob(4) / up34;

        dep_s2 = var(dep) .* (2:-0.5:0.5).';

        dep_mu = repmat([min(mean(dep(dep < 0)),-tol); max(mean(dep(dep > 0)),tol)],2,1);
        dep_mu(1) = -1 * (abs(dep_mu(1)) .* 1.25);
        dep_mu(4) = dep_mu(4) .* 1.25;

        x0 = [dep_s2; dep_mu];
        lb = [zeros(4,1); -Inf; tol; -Inf; tol];
        ub = [Inf(4,1); 0; Inf; 0; Inf];

        ai = [-1 1 0 0 0 0 0 0; 0 0 -1 1 0 0 0 0; 0 0 0 0 up1 up2 0 0; 0 0 0 0 0 0 -up3 -up4];
        bi = ones(4,1) .* -tol;
        ae = [];
        be = [];

    end

end
