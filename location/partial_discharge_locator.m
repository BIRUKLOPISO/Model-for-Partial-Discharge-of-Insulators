function partial_discharge_locator()
    % PARTIAL_DISCHARGE_LOCATOR - Estimates location of partial discharge in cables/wires
    % Using Time Domain Reflectometry (TDR) principles
    
    %% User Input Parameters
    fprintf('=== PARTIAL DISCHARGE LOCATOR ===\n\n');
    
    % Cable parameters
    vp = input('Enter velocity of propagation (as fraction of c) [0.66]: ');
    if isempty(vp)
        vp = 0.66; % Default for typical power cable
    end
    
    cable_length = input('Enter total cable length (meters) [100]: ');
    if isempty(cable_length)
        cable_length = 100;
    end
    
    % Simulation parameters
    fs = input('Enter sampling frequency (Hz) [1e9]: ');
    if isempty(fs)
        fs = 1e9; % 1 GHz sampling
    end
    
    %% Calculate Wave Velocity
    c = 3e8; % Speed of light in vacuum (m/s)
    v = vp * c; % Actual wave velocity in cable
    
    fprintf('\nWave velocity in cable: %.2e m/s\n', v);
    
    %% Generate Simulated PD Signal
    fprintf('\n--- Generating Simulated PD Signal ---\n');
    
    % Ask for PD location
    actual_distance = input('Enter actual PD distance from source (meters) [30]: ');
    if isempty(actual_distance)
        actual_distance = 30;
    end
    
    % Calculate time delay
    time_delay = (2 * actual_distance) / v; % Round trip time
    
    % Create time vector
    t_max = (2 * cable_length) / v * 1.5; % 1.5x round trip time
    t = linspace(0, t_max, round(t_max * fs));
    
    % Generate PD pulse
    signal = zeros(size(t));
    
    % Initial pulse (source)
    pulse_width = 10e-9; % 10 ns pulse
    initial_pulse = exp(-((t - 20e-9) / (pulse_width/2)).^2 * 4);
    signal = signal + initial_pulse;
    
    % Reflected pulse from PD (with attenuation and dispersion)
    attenuation = 0.7; % Signal attenuation factor
    reflection_coeff = 0.3; % Reflection coefficient at PD site
    
    % Reflected pulse from the PD site
signal = signal + attenuation * reflection_coeff * exp(-((t - time_delay - 20e-9) / pulse_width).^2 * 4);
    
    
    % Add noise
    noise_level = 0.02;
    signal = signal + noise_level * randn(size(t));
    
    %% Detect PD Location
    fprintf('\n--- Detecting PD Location ---\n');
    
    % Find peaks in the signal
    [peaks, locs] = findpeaks(signal, 'MinPeakHeight', 0.1, 'MinPeakDistance', 50);
    
    if length(locs) >= 2
        % First peak is initial pulse, second is reflection
        initial_idx = locs(1);
        reflection_idx = locs(2);
        
        % Calculate time difference
        time_diff = t(reflection_idx) - t(initial_idx);
        
        % Calculate distance to PD
        estimated_distance = (time_diff * v) / 2;
        
        fprintf('Time delay to reflection: %.2f ns\n', time_diff * 1e9);
        fprintf('Estimated PD distance: %.2f meters\n', estimated_distance);
        fprintf('Actual PD distance: %.2f meters\n', actual_distance);
        fprintf('Error: %.2f meters (%.2f%%)\n', ...
            abs(estimated_distance - actual_distance), ...
            abs(estimated_distance - actual_distance)/actual_distance * 100);
    else
        fprintf('Could not detect clear reflection peak\n');
        estimated_distance = NaN;
    end
    
    %% Visualization
    figure('Position', [100, 100, 1200, 800]);
    
    % Plot 1: Time domain signal
    subplot(2,2,1);
    plot(t*1e9, signal, 'b-', 'LineWidth', 1.5);
    xlabel('Time (ns)');
    ylabel('Amplitude');
    title('Time Domain Signal');
    grid on;
    hold on;
    
    % Mark detected peaks
    if length(locs) >= 2
        plot(t(locs(1))*1e9, signal(locs(1)), 'ro', 'MarkerSize', 10, 'LineWidth', 2);
        plot(t(locs(2))*1e9, signal(locs(2)), 'ro', 'MarkerSize', 10, 'LineWidth', 2);
        text(t(locs(1))*1e9, signal(locs(1))+0.05, 'Initial Pulse', 'HorizontalAlignment', 'center');
        text(t(locs(2))*1e9, signal(locs(2))+0.05, 'PD Reflection', 'HorizontalAlignment', 'center');
    end
    
    % Plot 2: Distance domain representation
    subplot(2,2,2);
    distance = (t * v) / 2; % Convert time to one-way distance
    plot(distance, signal, 'r-', 'LineWidth', 1.5);
    xlabel('Distance from source (m)');
    ylabel('Amplitude');
    title('Distance Domain Representation');
    grid on;
    hold on;
    
    % Mark PD location
    xline(actual_distance, 'g--', 'LineWidth', 2, 'Label', 'Actual PD');
    if ~isnan(estimated_distance)
        xline(estimated_distance, 'r--', 'LineWidth', 2, 'Label', 'Estimated PD');
    end
    
    xlim([0, cable_length]);
    
    % Plot 3: Waterfall/Spectrogram (for multiple measurements)
    subplot(2,2,3);
    % Create synthetic multiple measurements
    num_measurements = 10;
    measurements = repmat(signal, num_measurements, 1);
    % Add some variation
    for i = 1:num_measurements
        measurements(i,:) = measurements(i,:) + 0.01 * randn(1, length(signal));
    end
    
    imagesc(t*1e9, 1:num_measurements, measurements);
    xlabel('Time (ns)');
    ylabel('Measurement Number');
    title('Multiple PD Measurements');
    colorbar;
    
    % Plot 4: Cable diagram
    subplot(2,2,4);
    axis off;
    
    % Draw cable
    rectangle('Position', [10, 5, 80, 2], 'FaceColor', [0.8 0.8 0.8], 'EdgeColor', 'k');
    text(50, 8, sprintf('Cable Length: %.1f m', cable_length), 'HorizontalAlignment', 'center');
    
    % Mark source
    rectangle('Position', [5, 4, 5, 4], 'FaceColor', 'g', 'EdgeColor', 'k');
    text(7.5, 3, 'Source', 'HorizontalAlignment', 'center');
    
    % Mark PD location
    pd_x = 10 + (actual_distance/cable_length)*80;
    rectangle('Position', [pd_x-2, 4, 4, 4], 'FaceColor', 'r', 'EdgeColor', 'k');
    text(pd_x, 3, sprintf('PD\n(%.1f m)', actual_distance), 'HorizontalAlignment', 'center');
    
    % Mark estimated location if available
    if ~isnan(estimated_distance)
        est_x = 10 + (estimated_distance/cable_length)*80;
        line([est_x est_x], [5 7], 'Color', 'b', 'LineStyle', '--', 'LineWidth', 2);
        text(est_x, 9, sprintf('Estimated\n(%.1f m)', estimated_distance), ...
            'HorizontalAlignment', 'center', 'Color', 'b');
    end
    
    title('Physical Cable Layout');
    
    %% Analysis Summary
    fprintf('\n=== ANALYSIS SUMMARY ===\n');
    fprintf('Cable length: %.1f m\n', cable_length);
    fprintf('Wave velocity: %.2e m/s (%.2f%% of c)\n', v, vp*100);
    fprintf('Sampling frequency: %.2f MHz\n', fs/1e6);
    fprintf('Time resolution: %.2f ns\n', 1/fs * 1e9);
    fprintf('Distance resolution: %.2f m\n', v/(2*fs));
    
    if ~isnan(estimated_distance)
        fprintf('\nPD Location Results:\n');
        fprintf('  Actual: %.2f m from source\n', actual_distance);
        fprintf('  Estimated: %.2f m from source\n', estimated_distance);
        fprintf('  Error: %.2f m\n', abs(estimated_distance - actual_distance));
    end
    
    %% Additional Features
    
    % Ask if user wants to simulate with different parameters
    fprintf('\n--- Simulation Options ---\n');
    disp('1. Run again with different parameters');
    disp('2. Export results to file');
    disp('3. Exit');
    
    choice = input('Select option (1-3) [3]: ');
    if isempty(choice)
        choice = 3;
    end
    
    switch choice
        case 1
            partial_discharge_locator(); % Recursive call for new simulation
        case 2
            export_results(t, signal, actual_distance, estimated_distance, v);
        case 3
            fprintf('Exiting...\n');
    end
end

function export_results(t, signal, actual_distance, estimated_distance, v)
    % Export results to file
    filename = sprintf('pd_results_%s.txt', datestr(now, 'yyyymmdd_HHMMSS'));
    fid = fopen(filename, 'w');
    
    fprintf(fid, 'PARTIAL DISCHARGE LOCATION ANALYSIS\n');
    fprintf(fid, '===================================\n');
    fprintf(fid, 'Date: %s\n\n', datestr(now));
    
    fprintf(fid, 'PARAMETERS:\n');
    fprintf(fid, 'Wave velocity: %.2e m/s\n', v);
    fprintf(fid, 'Actual PD distance: %.2f m\n', actual_distance);
    fprintf(fid, 'Estimated PD distance: %.2f m\n', estimated_distance);
    fprintf(fid, 'Error: %.2f m\n', abs(estimated_distance - actual_distance));
    
    % Save signal data
    fprintf(fid, '\nSIGNAL DATA (time, amplitude):\n');
    for i = 1:100:length(t) % Save every 100th point to keep file manageable
        fprintf(fid, '%.2e, %.4f\n', t(i), signal(i));
    end
    
    fclose(fid);
    fprintf('Results exported to: %s\n', filename);
end