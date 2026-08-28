Files:
	Lab1 folder:			source code files of sobel_{version_number}.c. Output
					of measurement time is written in the defined file
					eg: #define RESULTS_FILE "measurements_3.6_def"	
	
	stats.c: 			gets as an input the file of the measurements
					eg: #define INPUT_FILE "Lab1/measurements_3.6_def"
					and prints the computed MEAN and STD throwing
					out the outliers
	
	run.sh:				script that compiles and runs the sobel version 
					of the EXECUTABLES from the makefile 12 times with
 					a sleep of some seconds in between as long as the
					stats.c for the analysis of the test. Note that to
					run a test the makefile and the file paths of stats.c
					and sobel_{version_number}.c need to be updated
	
	Final_Report.docs:			a report where we discuss the code implementation
					and the results of the the project 

	LAB1_metrics.xlsx:		excel file with the measurements data and some analysis
					on them with diagrams

	pc_specs.txt:			txt file with the characteristics of the machine and 						environment that the tests were run listed by the 						commands: $lscp, $free -h, $uname -a, $icx --version
	
	makefile:			the makefile we used to compile each version	


	