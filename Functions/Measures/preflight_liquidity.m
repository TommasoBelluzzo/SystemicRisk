function decision = preflight_liquidity(dataset,settings)

    decision = preflight_decision(true,"","");

    if (~all(isfield(dataset,{'Prices','Volumes','Capitalizations'})))
        decision = preflight_decision(false,"SystemicRisk:InvalidLiquidityDataset","Liquidity requires prices, volumes and capitalizations.");
        return;
    end

    [t,n] = size(dataset.Returns);
    r = dataset.Returns;
    v = dataset.Volumes;
    mag_r = floor(round((log(abs(r(:))) ./ log(10)),15));
    mag_r(~isfinite(mag_r)) = [];
    mag_r = round(abs(mean(mag_r)),0);
    mag_v = floor(round((log(abs(v(:))) ./ log(10)),15));
    mag_v(~isfinite(mag_v)) = [];
    mag_v = round(mean(mag_v),0);
    mag = 10^(mag_r + mag_v);

    if (~isfinite(mag) || mag < 1 || mag ~= floor(mag))
        decision = preflight_decision(false,"SystemicRisk:InvalidLiquidityDataset","Returns and volumes do not define a valid ILLIQ magnitude.");
        return;
    end

    offsets = get_distress_offsets(dataset.Dates,dataset.DefaultDates);
    lengths = repmat(t,1,n);
    present = ~isnan(offsets);
    lengths(present) = offsets(present) - 1;
    sv = [];

    if (isfield(dataset,'StateVariables'))
        sv = dataset.StateVariables;
    end

    q = settings.MEMQ;
    p = settings.MEMP;
    z = size(sv,2);

    switch (settings.MEMType)
        case "baseline"
            parameters = q + p + z + 1;
            offset = max([z q p]);
        case "asymmetric"
            parameters = (2 * q) + p + z + 1;
            offset = max([z q p]);
        case "asymmetric_power"
            parameters = (2 * q) + p + z + 2;
            offset = max([z q p]);
        case "spline"
            parameters = q + p + z + 18;
            offset = max(q,p);
    end

    for i = 1:n
        len = lengths(i);

        if (len <= max(settings.LongWindowLength,offset + parameters))
            decision = preflight_decision(false,"SystemicRisk:InvalidLiquidityDataset",sprintf('Firm %d has insufficient pre-default observations for the configured windows or MEM dimension.',i));
            return;
        end

        input = mag .* (abs(r(1:len,i)) ./ v(1:len,i));
        input(~isfinite(input) | (input == 0)) = NaN;
        imputation = mean(input,'omitnan');

        if (~isfinite(imputation) || imputation <= 0 || any(input < 0))
            decision = preflight_decision(false,"SystemicRisk:InvalidLiquidityDataset",sprintf('Firm %d requires positive ILLIQ observations and a finite positive imputation mean.',i));
            return;
        end
    end

end
