% [INPUT]
% chi = A float n-by-n-by-t matrix [0,1] representing the time-varying Chi coefficients.
%
% [OUTPUT]
% achi = A row vector of floats [0,1] of length t representing the Average Chi.
% adr = A row vector of floats [0,1] of length t representing the Asymptotic Dependence Rate.

function [achi,adr] = chi_metrics(chi)

    [n1,n2,t] = size(chi);
    n = min(n1,n2);

    achi = zeros(t,1);
    adr = zeros(t,1);

    for k = 1:t
        chi_k = chi(:,:,k);

        adr_num = 0;
        chi_sum = 0;
        den = 0;

        for i = 1:n
            for j = 1:n
                if (i == j)
                    continue;
                end

                chi_kij = chi_k(i,j);

                if (isnan(chi_kij))
                    continue;
                end

                if (chi_kij > 0)
                    adr_num = adr_num + 1;
                end

                chi_sum = chi_sum + chi_kij;
                den = den + 1;
            end
        end

        achi(k) = chi_sum / den;
        adr(k) = adr_num / den;
    end

end