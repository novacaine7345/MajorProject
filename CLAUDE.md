# Prompts

Prompts given to Claude in this project, in order.

## 1. Read main.py

> read the File 'main.py'

## 2. Send real MNIST images

> modify it to send read MNIST data images

## 3. Dual-device demo UI

> Build a user interface to demo the sending of each image and receiving, getting the answer and its confidence value back.
> Design Layout :
> 1. The main window is divided vertically into two. both serving the same purpose, a ribbon on the top of the window with a start/stop button and a timer.
> 2. each vertically divided sub window contains a list of all the test images and their names, as well as an red/green indicator.
> 3. The application sends data to two devices connected to the computer via COM port
> 4. when the start button is pressed, the timer start and the application sends the MNIST data to both devices and waits for the response(digit, confidence value) from the device before sending the next image.
> 5. The application will be sending Images to both devices simultaneously and will be timing them.
> 6. The indicator next to the image will be red if the image has not been sent to the device / is in the process of sending it and will turn green once the result is verified.
> 7. Once all images have been sent and received, the application will show the time taken by each device and also show its accuracy.

## 4. Check myenv

> check myenv for pyserial now

## 5. Create this file

> create a claude.md file and store all given prompts in that

## 6. Describe the CNN

> create a consice description of the CNN in the file "major_1.py"

## 7. Reading .sof files

> can you read a .sof file?

> can you read the top.sof file?

## 8. Compare the Pico–FPGA interface contract with mnist_demo.py

> This is the pin connection diagram of the pico -> FPGA. read it and compare it to the mnist_demo.py program to find any discrepencies.

(Attached: Pico_FPGA_CNN_Interface_Contract_v1.0.pdf)

## 9. Infer FPGA details from the .sof

> "To fix 1–4, ask the FPGA team three things" can you infer this from the .sof file?

## 10. Build the calibration

> do it

## 11. Check main.py against the protocol

> I sent a communication protocol pdf. does the main.py program conform to the standards set in that pdf?

## 12. Bare-bones single-image sender and Pico firmware

> you wrote the code of the program "mnist_demo.py". can you create a bare-bones version to send one image to the pico, and create a .ino file to send the mnist data to the fpga and get the results back. according to the protocol standards set earlier

## 13. Pin mapping

> which pins should I connect them to on the FPGA?

(Followed by a Raspberry Pi Pico 2 W pinout diagram.)

## 14. Updated interface specification

(Sent Pico_FPGA_Interface_Specification.pdf with no message; the firmware was updated to match it.)

## 15. Review the FPGA RTL

> C:\Users\Samee\Downloads\lenet5_fpga_rtl_clean
>
> in this file are all of the fpga files for your reference. go through them and see if any changes need to be made

## 16. Add the FPGA reference model

> sure

(Accepting the offer to add the bit-exact FPGA model to the project and use it in send_one_image.py.)

## 17. Firmware status and board

> have you updated the .ino file? y/n

> note: I have the raspberry pi pico w not 2w. also, which file should I upload to the pico? basic or bridge?

## 18. First hardware run fails

> Image 0, label 7, round trip 5.2 ms
> Pico reported FPGA error (last FPGA status 0xFF)

(Repeated once; then:)

> i used the bitstreams/top.sof file

(Then pasted the first diagnostic sketch's output: every status read returned 0x00, including the unknown opcode 0x00.)

## 19. Diagnostic v2 result

> I've checked all pins and they are correctly seated. but im still getting this error

(Screenshot of diagnostic v2: every reply 0xFF, logits all -1, MISO low at idle.)

## 20. Identify the FPGA board

> ON top of the board it is printed EP4CE6E22. I've added an image

> the number by 50M is 24/25

(The board's 50 MHz clock is on PIN_24/25, but top.qsf had sys_clk on PIN_23 and rst_n on PIN_25. top.qsf was changed to sys_clk on PIN_24 and rst_n on PIN_28 with a weak pull-up, and the project was recompiled.)

## 21. Diagnostic after the pin fix

(Screenshot of diagnostic v2 with the rebuilt bitstream: the FPGA now drives MISO, but every result matches it receiving each byte shifted right by one bit.)

## 22. Diagnostic v3 result

(Screenshot of diagnostic v3: every reply 0xFF in all five SPI configurations, including bit-bang.)

(Then pasted the updated v3 output: MISO low at idle, but reset status 0xFF in every configuration, so nothing drives MISO. The fixed top.sof was then programmed onto the FPGA over JTAG from this PC.)

## 23. Which bitstream, and pin changes

> should I flash the .jic file or the .sof file?

> have you made any changes to the FPGA pin configuration?

## 24. Hardware debugging continues

> Image 0, label 7, round trip 112.4 ms
> Pico reported FPGA timeout (last FPGA status 0x00)
>
> still the same error

(A pin-probe FPGA design showed the clock on PIN_24, SCK and MOSI reaching the FPGA, but CS not reaching PIN_34.)

> I rechecked the pins and there was a short on the CS pin. try again

> run again.

## 25. Link working

(Pasted diagnostic v3: every SPI configuration PASS with exact logits. Then pasted send_one_image.py output: image 0 predicted 7, logits matching the FPGA reference model exactly.)

## 26. Get the demo GUI working

> okay, now remember the mnist_demo GUI that you built, can you get that working?

## 27. Project summary for documentation

> For this project we need to create a document. to make this document, I need a summary of the things done here. Include only system architechture and important solutions. do not include the problems and how they were solved.

> This paragraph is for another cluade instance. curate it for the instance

## 28. Questions from the documentation instance

> these are some questions from the other instance. answer them for him

(Pasted questions: training framework (TensorFlow/Keras vs the PyTorch lenet5_mnist.pth), whether the synthesis and Fmax figures are current, and whether the Pico uses PIO for SPI.)

## 29. Explain the communication protocols

> explain the communication protocol between the computer and the pico, and between the pico and the FPGA

## 30. Latest bitstream location

> where is the latest top.sof file?

## 31. Port major_1.py to a Raspberry Pi 4

> Modify the Major_1.py file to run on a raspberry pi 4, add
> 1. SPI interface for communication with a microcontroller, take the protocol from the mnist_demo.py file
> 2. add a return function after the CNN to return the predicted value of the image and the CNN's confidence value
> remove:
> 1. The function to return the weights and biases to the user
>
> create:
> 1. a brief of your work here to give to another claude instance
